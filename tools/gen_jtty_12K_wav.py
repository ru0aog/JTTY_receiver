#!/usr/bin/env python3  
# tools/gen_jtty_wav.py  
# JTTY WAV generator: original TEXT5/CRC/TBCC/GRAY4 codec + CPFSK/AWGN.  
# Backward-compatible CLI; launch GUI with --gui.  
import argparse  
import json  
import math  
import os  
import wave  
from pathlib import Path  
  
import numpy as np  
  
DEFAULT_FS = 12000  
SUPPORTED_FS = (12000, 16000)  
TONE_STEP = 31.25  
SYMBOL_S = 0.032  
N_SYNC = 13  
IS13 = [0, 2, 2, 3, 0, 0, 3, 2, 1, 3, 1, 2, 0]  
G0, G1 = 0o1167, 0o1545  
CRC_POLY = 0x80F  
GRAY4 = [0, 1, 3, 2]  
ALPHABET = ("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  
            " +-./?!\"#$%,&*()_'=[]{}<>|:;")  
TAIL_S = 0.1  
MAX_FRAMES = 16          # как JTTY_MAX_FRAMES в jtty_tx.cpp  
MAX_TEXT_LEN = 80        # 16 кадров * 5 символов  
  
  
def samples_per_symbol(fs):  
    n = round(fs * SYMBOL_S)  
    if not math.isclose(n / fs, SYMBOL_S, abs_tol=1e-12):  
        raise ValueError(f"{fs} Гц не даёт целое число отсчётов на символ")  
    return n  
  
  
def _parity(x):  
    return bin(x & 0x3FF).count("1") & 1  
  
  
def crc12(info34):  
    reg = 0  
    for b in info34:  
        fb = ((reg >> 11) ^ b) & 1  
        reg = ((reg << 1) & 0xFFF) ^ (CRC_POLY if fb else 0)  
    return reg  
  
  
def normalize_jtty(text):  
    """Аналог normalize_jtty() из jtty_tx.cpp:  
    uppercase, '~' -> пробел, схлопывание пробелов, недопустимые -> '#'."""  
    text = text.upper().replace("~", " ")  
    out = []  
    prev_space = True  # схлопывает и ведущие пробелы  
    for c in text:  
        if c.isspace():  
            c = " "  
        if c == " ":  
            if prev_space:  
                continue  
            prev_space = True  
            out.append(c)  
        else:  
            if c not in ALPHABET:  
                c = "#"  
            prev_space = False  
            out.append(c)  
    # убрать хвостовой пробел  
    if out and out[-1] == " ":  
        out.pop()  
    return "".join(out)  
  
  
def text5_payload(text, eom):  
    """5 символов -> payload34 (совместимо с jtty_tx.cpp:351-365)."""  
    top30 = 0  
    for i in range(5):  
        c = text[i] if i < len(text) else " "  
        ix = ALPHABET.find(c)  
        if ix < 0:  
            raise ValueError(f"символ вне алфавита JTTY: {c!r}")  
        top30 = 64 * top30 + ix  
    n32 = 4 * top30 + 3  
    return (n32 << 2) | (1 if eom else 0)  
  
  
def build_frame(payload34):  
    """payload34 -> itone[59] (совместимо с jtty_tx.cpp:483-505)."""  
    info = [(payload34 >> (33 - i)) & 1 for i in range(34)]  
    crc = crc12(info)  
    info += [(crc >> (11 - i)) & 1 for i in range(12)]  
  
    reg10 = 0  
    for t in range(9):  
        reg10 = (reg10 << 1) | info[46 - 9 + t]  
  
    itone = list(IS13)  
    for i in range(46):  
        reg10 = ((reg10 << 1) | info[i]) & 0x3FF  
        b0 = _parity(reg10 & G0)  
        b1 = _parity(reg10 & G1)  
        itone.append(GRAY4[(b0 << 1) | b1])  
    return itone  
  
  
def message_frames(text):  
    """Текст -> TEXT5-атомы по 5 символов; EOM только у последнего.  
    Текст нормализуется как в jtty_tx.cpp; длина ограничена 80 символами  
    (16 кадров), как в эталонном передатчике."""  
    text = normalize_jtty(text)  
    if not text:  
        raise ValueError("пустое сообщение после нормализации")  
    if len(text) > MAX_TEXT_LEN:  
        raise ValueError(  
            f"сообщение длиннее {MAX_TEXT_LEN} символов "  
            f"({len(text)}): не помещается в {MAX_FRAMES} кадров JTTY")  
    atoms = [text[i:i + 5] for i in range(0, len(text), 5)]  
    return [build_frame(text5_payload(a, eom=(i == len(atoms) - 1)))  
            for i, a in enumerate(atoms)]  
  
  
def synth(frames, f0, fs=DEFAULT_FS, offset=0.0, drift=0.0,  
          gap_s=0.5, lead_s=0.5, random_phase=False, rng=None):  
    """itone-кадры -> float32 CPFSK с непрерывной фазой.  
  
    Дрейф считается по абсолютному времени файла (не замирает в паузах).  
    100-мс хвост нижнего тона добавляется один раз в конце передачи,  
    как в jtty_tx.cpp (tail_tone)."""  
    nsym = samples_per_symbol(fs)  
    lead = np.zeros(int(round(fs * lead_s)), dtype=np.float32)  
    gap = np.zeros(int(round(fs * gap_s)), dtype=np.float32)  
    tail = int(round(fs * TAIL_S))  
    phase = (float(rng.uniform(0.0, 2.0 * np.pi))  
             if random_phase and rng is not None else 0.0)  
    t = 0.0  
    parts = [lead]  
    t += len(lead) / fs  # дрейф идёт и во время lead  
  
    for idx, fr in enumerate(frames):  
        frame_samples = len(fr) * nsym  
        # хвост f0 только после последнего кадра передачи  
        seg_tail = tail if idx == len(frames) - 1 else 0  
        seg = np.empty(frame_samples + seg_tail, dtype=np.float32)  
        for i in range(len(seg)):  
            f = f0 + offset + drift * t  
            if i < frame_samples:  
                f += fr[i // nsym] * TONE_STEP  
            phase += 2.0 * np.pi * f / fs  
            seg[i] = np.sin(phase)  
            t += 1.0 / fs  
        parts.append(seg)  
        if idx != len(frames) - 1:  
            parts.append(gap)  
            t += len(gap) / fs  # дрейф продолжается во время паузы  
  
    return np.concatenate(parts)  
  
  
def add_noise(sig, snr_db, seed=0):  
    """SNR относительно средней мощности всего файла (file SNR)."""  
    rng = np.random.default_rng(seed)  
    noise = rng.standard_normal(len(sig)).astype(np.float32)  
    ps = float(np.mean(sig ** 2)) or 1.0  
    pn = float(np.mean(noise ** 2)) or 1.0  
    return sig + noise * np.sqrt(ps / pn * 10.0 ** (-snr_db / 10.0))  
  
  
def write_wav(path, x, fs=DEFAULT_FS):  
    x = np.asarray(x, dtype=np.float32)  
    peak = float(np.max(np.abs(x))) if x.size else 0.0  
    clipped = int(np.count_nonzero(np.abs(x) > 1.0))  
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)  
    path = Path(path)  
    path.parent.mkdir(parents=True, exist_ok=True)  
    with wave.open(str(path), "wb") as w:  
        w.setnchannels(1)  
        w.setsampwidth(2)  
        w.setframerate(fs)  
        w.writeframes(pcm.tobytes())  
    return {"peak": peak, "clipped_samples": clipped, "frames": len(pcm)}  
  
  
def generate(args, fs=None):  
    """Общая функция генерации для GUI и CLI."""  
    fs = int(fs or args.sample_rate)  
    if fs not in SUPPORTED_FS:  
        raise ValueError(f"Поддерживаются частоты: {SUPPORTED_FS}")  
    rng = np.random.default_rng(None if args.random_seed else args.seed)  
  
    if args.no_signal:  
        dur = args.dur if args.dur > 0 else 18.0  
        sig = (rng.standard_normal(int(round(fs * dur))) * 0.1).astype(np.float32)  
        nframes = 0  
    else:  
        frames = message_frames(args.text) * args.repeat  
        sig = synth(frames, args.f0, fs=fs, offset=args.offset,  
                    drift=args.df, gap_s=args.gap,  
                    random_phase=args.random_phase, rng=rng)  
        sig = add_noise(sig, args.snr,  
                        None if args.random_seed else args.seed)  
        nframes = len(frames)  
  
    stats = write_wav(args.out, sig, fs)  
    return {  
        "path": str(args.out), "sample_rate": fs,  
        "duration": stats["frames"] / fs, "nframes": nframes,  
        "peak": stats["peak"], "clipped_samples": stats["clipped_samples"],  
    }  
  
  
def _parser():  
    ap = argparse.ArgumentParser(description="JTTY WAV generator")  
    ap.add_argument("--text", default="RU0AOG/B RU0AOG/B TESTING BEACON")  
    ap.add_argument("--f0", type=float, default=953.125)  
    ap.add_argument("--snr", type=float, default=20.0, help="file SNR, дБ")  
    ap.add_argument("--offset", type=float, default=0.0)  
    ap.add_argument("--df", type=float, default=0.0, help="дрейф, Гц/с")  
    ap.add_argument("--repeat", type=int, default=1)  
    ap.add_argument("--gap", type=float, default=0.5)  
    ap.add_argument("--no-signal", action="store_true")  
    ap.add_argument("--dur", type=float, default=0.0)  
    ap.add_argument("--seed", type=int, default=0)  
    ap.add_argument("--random-seed", action="store_true")  
    ap.add_argument("--random-phase", action="store_true")  
    ap.add_argument("--sample-rate", type=int, choices=SUPPORTED_FS,  
                    default=DEFAULT_FS)  
    ap.add_argument("--out", default="jtty_test.wav")  
    return ap  
  
  
# ------------------------------- Tkinter GUI -------------------------------  
  
class JttyGeneratorGUI:  
    PROFILE_PRESETS = {  
        "Clean": dict(snr=20.0, offset=0.0, df=0.0, repeat=1, gap=0.5,  
                      no_signal=False),  
        "Sensitivity": dict(snr=-15.0, offset=0.0, df=0.0, repeat=3, gap=0.5,  
                            no_signal=False),  
        "AFC Offset +50": dict(snr=5.0, offset=50.0, df=0.0, repeat=3, gap=0.5,  
                               no_signal=False),  
        "AFC Offset -50": dict(snr=5.0, offset=-50.0, df=0.0, repeat=3, gap=0.5,  
                               no_signal=False),  
        "Frequency Drift": dict(snr=5.0, offset=0.0, df=0.5, repeat=3, gap=0.5,  
                                no_signal=False),  
        "Noise Only": dict(snr=20.0, offset=0.0, df=0.0, repeat=1, gap=0.5,  
                           no_signal=True),  
        "Long Beacon": dict(snr=10.0, offset=0.0, df=0.0, repeat=10, gap=0.5,  
                            no_signal=False),  
        "Weak Signal": dict(snr=-18.0, offset=0.0, df=0.0, repeat=5, gap=0.5,  
                            no_signal=False),  
    }  
  
    def __init__(self, root):  
        import tkinter as tk  
        from tkinter import ttk  
        self.tk, self.ttk = tk, ttk  
        self.root = root  
        root.title("JTTY WAV Generator")  
        root.minsize(720, 600)  
        self.vars = {}  
        self._build()  
        self._set_profile_values("Clean")  
  
    def var(self, name, value):  
        v = self.tk.BooleanVar(value=value) if isinstance(value, bool) else self.tk.StringVar(value=str(value))  
        self.vars[name] = v  
        return v  
  
    def _entry(self, parent, label, name, default, row, col=0, width=18):  
        ttk = self.ttk  
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=6, pady=5)  
        v = self.var(name, default)  
        e = ttk.Entry(parent, textvariable=v, width=width)  
        e.grid(row=row, column=col + 1, sticky="ew", padx=6, pady=5)  
        return e  
  
    def _check(self, parent, label, name, default, row, col=0):  
        v = self.var(name, default)  
        self.ttk.Checkbutton(parent, text=label, variable=v).grid(  
            row=row, column=col, columnspan=2, sticky="w", padx=6, pady=5)  
        return v  
  
    def _build(self):  
        tk, ttk = self.tk, self.ttk  
        outer = ttk.Frame(self.root, padding=10)  
        outer.pack(fill="both", expand=True)  
  
        header = ttk.Frame(outer)  
        header.pack(fill="x", pady=(0, 8))  
        ttk.Label(header, text="JTTY WAV Generator",  
                  font=("Segoe UI", 16, "bold")).pack(side="left")  
        ttk.Label(header, text="TEXT5 · CRC-12 · TBCC · CPFSK",  
                  foreground="#557").pack(side="right")  
  
        profile = ttk.LabelFrame(outer, text="Профили испытаний", padding=8)  
        profile.pack(fill="x", pady=(0, 8))  
        self.profile_var = tk.StringVar(value="Clean")  
        self.profile_combo = ttk.Combobox(  
            profile, textvariable=self.profile_var,  
            values=list(self.PROFILE_PRESETS), state="readonly", width=22)  
        self.profile_combo.pack(side="left", padx=(0, 8))  
        ttk.Button(profile, text="Применить", command=self._apply_profile).pack(side="left")  
        ttk.Button(profile, text="Сохранить текущий профиль…",  
                   command=self._save_profile).pack(side="left", padx=8)  
        ttk.Button(profile, text="Загрузить профиль…",  
                   command=self._load_profile).pack(side="left")  
  
        self.notebook = ttk.Notebook(outer)  
        self.notebook.pack(fill="both", expand=True)  
  
        signal = ttk.Frame(self.notebook, padding=12)  
        channel = ttk.Frame(self.notebook, padding=12)  
        output = ttk.Frame(self.notebook, padding=12)  
        self.notebook.add(signal, text="Сигнал")  
        self.notebook.add(channel, text="Канал и помехи")  
        self.notebook.add(output, text="Файл и генерация")  
  
        textbox = ttk.LabelFrame(signal, text="Текст передачи (TEXT5)", padding=8)  
        textbox.pack(fill="both", expand=True, pady=(0, 10))  
        self.text_widget = tk.Text(textbox, height=5, wrap="word", undo=True)  
        self.text_widget.pack(fill="both", expand=True)  
        self.text_widget.insert("1.0", "RU0AOG/B RU0AOG/B TESTING BEACON")  
        ttk.Label(textbox,  
                  text=f"Допустимый алфавит: {ALPHABET}\n"  
                       f"Максимум {MAX_TEXT_LEN} символов ({MAX_FRAMES} кадров). "  
                       "Недопустимые символы заменяются на '#'.",  
                  wraplength=650, foreground="#666",  
                  justify="left").pack(anchor="w", pady=(6, 0))  
  
        params = ttk.LabelFrame(signal, text="Параметры модуляции", padding=8)  
        params.pack(fill="x")  
        self.rate_var = self.var("rate", "Both (12 + 16 kHz)")  
        ttk.Label(params, text="Частота дискретизации").grid(row=0, column=0, sticky="w", padx=6, pady=5)  
        ttk.Combobox(params, textvariable=self.rate_var,  
                     values=["12 kHz", "16 kHz", "Both (12 + 16 kHz)"],  
                     state="readonly", width=23).grid(row=0, column=1, sticky="w", padx=6, pady=5)  
        self._entry(params, "Нижний тон f0, Гц", "f0", 953.125, 1)  
        self._entry(params, "Повторы", "repeat", 1, 2)  
        self._entry(params, "Пауза между кадрами, с", "gap", 0.5, 3)  
  
        chan_params = ttk.LabelFrame(channel, text="Частотные параметры", padding=8)  
        chan_params.pack(fill="x", pady=(0, 10))  
        self._entry(chan_params, "SNR по всему файлу, дБ", "snr", 20.0, 0)  
        self._entry(chan_params, "Частотное смещение, Гц", "offset", 0.0, 1)  
        self._entry(chan_params, "Линейный дрейф, Гц/с", "df", 0.0, 2)  
        checks = ttk.LabelFrame(channel, text="Дополнительные режимы", padding=8)  
        checks.pack(fill="x")  
        self._check(checks, "Случайная начальная фаза", "random_phase", True, 0)  
        self._check(checks, "Случайный seed при каждом запуске", "random_seed", False, 1)  
        self._check(checks, "Noise-only: генерировать только шум", "no_signal", False, 2)  
        self._entry(checks, "Длительность Noise-only, с", "dur", 18.0, 3)  
        self._entry(checks, "Seed", "seed", 0, 4)  
  
        filebox = ttk.LabelFrame(output, text="Выходной файл", padding=8)  
        filebox.pack(fill="x", pady=(0, 10))  
        self.out_var = self.var("out", "jtty_test.wav")  
        ttk.Entry(filebox, textvariable=self.out_var).pack(  
            side="left", fill="x", expand=True, padx=(0, 8))  
        ttk.Button(filebox, text="Обзор…", command=self._browse).pack(side="right")  
  
        info = ttk.LabelFrame(output, text="Формат", padding=8)  
        info.pack(fill="x", pady=(0, 10))  
        ttk.Label(info, text="Mono · PCM signed 16-bit · 12/16 kHz · 32 ms/symbol · 59 symbols/frame").pack(anchor="w")  
  
        self.generate_button = ttk.Button(output, text="Сгенерировать WAV",  
                                          command=self._generate)  
        self.generate_button.pack(fill="x", pady=(8, 6), ipady=7)  
        self.status = tk.StringVar(value="Готов к генерации")  
        ttk.Label(output, textvariable=self.status, wraplength=650).pack(fill="x", pady=4)  
        self.log = tk.Text(output, height=7, wrap="word", state="disabled")  
        self.log.pack(fill="both", expand=True, pady=(6, 0))  
  
    def _get_args(self, out_path, fs):  
        from types import SimpleNamespace  
        try:  
            repeat = int(self.vars["repeat"].get())  
            if repeat < 1:  
                raise ValueError("Повторы должны быть не меньше 1")  
            gap = float(self.vars["gap"].get())  
            f0 = float(self.vars["f0"].get())  
            snr = float(self.vars["snr"].get())  
            offset = float(self.vars["offset"].get())  
            df = float(self.vars["df"].get())  
            dur = float(self.vars["dur"].get())  
            seed = int(self.vars["seed"].get())  
            if gap < 0 or dur < 0:  
                raise ValueError("Пауза и длительность не могут быть отрицательными")  
            text = self.text_widget.get("1.0", "end-1c")  
            if not self.vars["no_signal"].get():  
                text = normalize_jtty(text)  
                if not text:  
                    raise ValueError("Введите текст для передачи")  
                if len(text) > MAX_TEXT_LEN:  
                    raise ValueError(  
                        f"Текст длиннее {MAX_TEXT_LEN} символов "  
                        f"({len(text)}): не помещается в {MAX_FRAMES} кадров JTTY")  
            return SimpleNamespace(  
                text=text, f0=f0, snr=snr, offset=offset, df=df,  
                repeat=repeat, gap=gap, no_signal=self.vars["no_signal"].get(),  
                dur=dur, seed=seed, random_seed=self.vars["random_seed"].get(),  
                random_phase=self.vars["random_phase"].get(),  
                sample_rate=fs, out=out_path)  
        except ValueError as exc:  
            raise ValueError(str(exc))  
  
    def _generate(self):  
        from tkinter import messagebox  
        try:  
            selected = self.rate_var.get()  
            rates = (12000, 16000) if selected.startswith("Both") else (  
                12000 if selected.startswith("12") else 16000,)  
            base = Path(self.out_var.get()).expanduser()  
            if not str(base).strip():  
                raise ValueError("Укажите имя выходного файла")  
            results = []  
            for fs in rates:  
                if len(rates) == 1:  
                    target = base  
                else:  
                    target = base.with_name(f"{base.stem}_{fs // 1000}k{base.suffix or '.wav'}")  
                args = self._get_args(str(target), fs)  
                results.append(generate(args, fs))  
            lines = []  
            warnings = []  
            for r in results:  
                lines.append(  
                    f"{r['path']}: {r['sample_rate']} Hz, {r['duration']:.2f} s, "  
                    f"кадров: {r['nframes']}, peak={r['peak']:.3f}, "  
                    f"clipping samples={r['clipped_samples']}")  
                if r["clipped_samples"]:  
                    warnings.append(  
                        f"{r['path']}: {r['clipped_samples']} отсчётов "  
                        "обрезано — фактический SNR файла искажён")  
            self._append_log("\n".join(lines + warnings))  
            self.status.set("Генерация завершена")  
            messagebox.showinfo("JTTY WAV Generator", "\n".join(lines + warnings))  
        except Exception as exc:  
            self.status.set("Ошибка генерации")  
            messagebox.showerror("Ошибка", str(exc))  
  
    def _append_log(self, text):  
        self.log.configure(state="normal")  
        self.log.insert("end", text + "\n\n")  
        self.log.see("end")  
        self.log.configure(state="disabled")  
  
    def _browse(self):  
        from tkinter import filedialog  
        path = filedialog.asksaveasfilename(  
            title="Сохранить WAV", defaultextension=".wav",  
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],  
            initialfile=Path(self.out_var.get()).name)  
        if path:  
            self.out_var.set(path)  
  
    def _set_profile_values(self, name):  
        values = self.PROFILE_PRESETS.get(name)  
        if not values:  
            return  
        for key, value in values.items():  
            self.vars[key].set(str(value) if not isinstance(value, bool) else value)  
  
    def _apply_profile(self):  
        name = self.profile_var.get()  
        if name in self.PROFILE_PRESETS:  
            self._set_profile_values(name)  
        else:  
            from tkinter import messagebox  
            messagebox.showwarning("Профиль", "Для пользовательского профиля используйте загрузку JSON.")  
  
    def _profile_data(self):  
        data = {k: v.get() for k, v in self.vars.items()}  
        data["text"] = self.text_widget.get("1.0", "end-1c")  
        data["rate"] = self.rate_var.get()  
        data["out"] = self.out_var.get()  
        return data  
  
    def _save_profile(self):  
        from tkinter import filedialog, messagebox  
        path = filedialog.asksaveasfilename(  
            title="Сохранить профиль", defaultextension=".json",  
            filetypes=[("JSON", "*.json")])  
        if not path:  
            return  
        try:  
            Path(path).write_text(json.dumps(self._profile_data(), ensure_ascii=False, indent=2),  
                                  encoding="utf-8")  
            messagebox.showinfo("Профиль", f"Профиль сохранён:\n{path}")  
        except Exception as exc:  
            messagebox.showerror("Профиль", str(exc))  
  
    def _load_profile(self):  
        from tkinter import filedialog, messagebox  
        path = filedialog.askopenfilename(  
            title="Загрузить профиль", filetypes=[("JSON", "*.json")])  
        if not path:  
            return  
        try:  
            data = json.loads(Path(path).read_text(encoding="utf-8"))  
            for key, value in data.items():  
                if key == "text":  
                    self.text_widget.delete("1.0", "end")  
                    self.text_widget.insert("1.0", str(value))  
                elif key == "rate":  
                    self.rate_var.set(str(value))  
                elif key == "out":  
                    self.out_var.set(str(value))  
                elif key in self.vars:  
                    self.vars[key].set(value)  
            messagebox.showinfo("Профиль", "Настройки загружены")  
        except Exception as exc:  
            messagebox.showerror("Профиль", str(exc))  
  
  
def run_gui():  
    import tkinter as tk  
    root = tk.Tk()  
    JttyGeneratorGUI(root)  
    root.mainloop()  
  
  
def main():  
    import sys  
    # Без аргументов — GUI; любые флаги — CLI-режим.  
    if len(sys.argv) == 1:  
        run_gui()  
        return  
    ap = _parser()  
    a = ap.parse_args()  
    if a.repeat < 1:  
        ap.error("--repeat должен быть не меньше 1")  
    if a.gap < 0 or a.dur < 0:  
        ap.error("--gap и --dur не могут быть отрицательными")  
    try:  
        result = generate(a, a.sample_rate)  
    except Exception as exc:  
        ap.error(str(exc))  
    print(f"{result['path']}: {result['duration']:.1f} с, "  
          f"{result['nframes']} кадров, FS={result['sample_rate']} Гц, "  
          f"f0={a.f0} Гц, offset={a.offset} Гц, drift={a.df} Гц/с, "  
          f"SNR={a.snr} дБ, peak={result['peak']:.3f}, "  
          f"clipping={result['clipped_samples']} samples")  
    if result["clipped_samples"]:  
        print(f"ВНИМАНИЕ: {result['clipped_samples']} отсчётов обрезано — "  
              "фактический SNR файла искажён")  
  
  
if __name__ == "__main__":  
    main()  
