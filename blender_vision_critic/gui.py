"""Tkinter control panel for the Nano Banana pipeline."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from blender_vision_critic.config import RunRequest
from blender_vision_critic.pipeline import run_wireframe_beam_pipeline


def run_pipeline_gui(seed_request: RunRequest) -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext
    except ImportError as exc:
        raise SystemExit("Tkinter is required for --ui but is not available.") from exc

    root = tk.Tk()
    root.title("Nano Banana Beam Pipeline")
    root.geometry("900x720")

    seed_config = seed_request.pipeline
    image_var = tk.StringVar(value=str(seed_request.image or ""))
    subject_var = tk.StringVar(value=seed_config.subject)
    output_var = tk.StringVar(value=str(seed_config.output_dir))
    mode_var = tk.StringVar(value=seed_config.mode)
    model_var = tk.StringVar(value=seed_config.model)
    verify_model_var = tk.StringVar(value=seed_config.verify_model)
    env_var = tk.StringVar(value=str(seed_config.env_file))
    stages_var = tk.StringVar(value=seed_config.stages or "")
    max_stages_var = tk.StringVar(
        value="" if seed_config.max_stages is None else str(seed_config.max_stages)
    )
    criteria_var = tk.StringVar(value=str(seed_config.criteria_count))
    granularity_var = tk.StringVar(value=str(seed_config.granularity))
    n_verifications_var = tk.StringVar(value=str(seed_config.n_verifications))
    dry_run_var = tk.BooleanVar(value=seed_config.dry_run)
    verify_stages_var = tk.BooleanVar(value=seed_config.verify_stages)
    leave_open_var = tk.BooleanVar(value=seed_request.leave_ui_running)

    def add_row(row: int, label: str, widget) -> None:
        tk.Label(root, text=label, anchor="w").grid(
            row=row, column=0, sticky="ew", padx=8, pady=4
        )
        widget.grid(row=row, column=1, sticky="ew", padx=8, pady=4)

    root.columnconfigure(1, weight=1)
    image_entry = tk.Entry(root, textvariable=image_var)
    add_row(0, "Image", image_entry)
    tk.Button(
        root,
        text="Browse",
        command=lambda: image_var.set(filedialog.askopenfilename() or image_var.get()),
    ).grid(row=0, column=2, sticky="ew", padx=8, pady=4)
    add_row(1, "Subject", tk.Entry(root, textvariable=subject_var))
    add_row(2, "Output dir", tk.Entry(root, textvariable=output_var))
    tk.Button(
        root,
        text="Browse",
        command=lambda: output_var.set(filedialog.askdirectory() or output_var.get()),
    ).grid(row=2, column=2, sticky="ew", padx=8, pady=4)
    add_row(3, "Mode", tk.OptionMenu(root, mode_var, "reduce", "build", "both"))
    add_row(4, "Model", tk.Entry(root, textvariable=model_var))
    add_row(5, "Verify model", tk.Entry(root, textvariable=verify_model_var))
    add_row(6, ".env file", tk.Entry(root, textvariable=env_var))
    add_row(7, "Stage names", tk.Entry(root, textvariable=stages_var))
    add_row(8, "Max stages", tk.Entry(root, textvariable=max_stages_var))
    add_row(9, "Criteria count", tk.Entry(root, textvariable=criteria_var))
    add_row(10, "Granularity", tk.Entry(root, textvariable=granularity_var))
    add_row(11, "N verifications", tk.Entry(root, textvariable=n_verifications_var))

    checks = tk.Frame(root)
    checks.grid(row=12, column=1, sticky="w", padx=8, pady=4)
    tk.Checkbutton(checks, text="Dry run", variable=dry_run_var).pack(side="left")
    tk.Checkbutton(checks, text="Verify stages", variable=verify_stages_var).pack(
        side="left", padx=10
    )
    tk.Checkbutton(
        checks, text="Leave UI running after run", variable=leave_open_var
    ).pack(side="left", padx=10)

    log_box = scrolledtext.ScrolledText(root, height=18)
    log_box.grid(row=14, column=0, columnspan=3, sticky="nsew", padx=8, pady=8)
    root.rowconfigure(14, weight=1)

    def log(message: str) -> None:
        root.after(0, lambda: (log_box.insert("end", message + "\n"), log_box.see("end")))

    def request_from_ui() -> RunRequest:
        max_value = max_stages_var.get().strip()
        config = seed_config.with_updates(
            subject=subject_var.get(),
            output_dir=Path(output_var.get()).expanduser(),
            mode=mode_var.get(),
            model=model_var.get(),
            dry_run=dry_run_var.get(),
            env_file=Path(env_var.get()).expanduser(),
            verify_model=verify_model_var.get(),
            verify_stages=verify_stages_var.get(),
            stages=stages_var.get().strip() or None,
            max_stages=int(max_value) if max_value else None,
            criteria_count=int(criteria_var.get()),
            granularity=int(granularity_var.get()),
            n_verifications=int(n_verifications_var.get()),
        )
        return seed_request.with_updates(
            image=Path(image_var.get()).expanduser() if image_var.get() else None,
            ui=True,
            leave_ui_running=leave_open_var.get(),
            pipeline=config,
        )

    def run_worker() -> None:
        try:
            request = request_from_ui()
            if request.image is None or not request.image.exists():
                raise RuntimeError("Choose an existing input image.")
            log("Starting NanoBananaWireframePipeline...")
            manifest = run_wireframe_beam_pipeline(
                request.pipeline,
                request.image,
                log=log,
            )
            log(json.dumps(manifest, indent=2))
            if not request.leave_ui_running:
                root.after(500, root.destroy)
        except Exception as exc:
            log(f"ERROR: {exc}")
            root.after(0, lambda: messagebox.showerror("Pipeline failed", str(exc)))

    def start_run() -> None:
        threading.Thread(target=run_worker, daemon=True).start()

    button_row = tk.Frame(root)
    button_row.grid(row=13, column=1, sticky="w", padx=8, pady=6)
    tk.Button(button_row, text="Run Pipeline", command=start_run).pack(side="left")
    tk.Button(button_row, text="Quit", command=root.destroy).pack(side="left", padx=8)

    root.mainloop()
