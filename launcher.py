import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

BASE_DIR = Path(__file__).resolve().parent
DRAW_ZONES_SCRIPT = BASE_DIR / "draw_zones.py"
ANALYTICS_SCRIPT = BASE_DIR / "ultralytics_stream_example.py"


def _safe_stem(source: str) -> str:
    """Derive a filesystem-safe stem from either a local path or an RTSP URL."""
    if "://" in source:
        sanitized = re.sub(r"[^a-zA-Z0-9_-]+", "_", source.split("://", 1)[1]).strip("_")
        return sanitized[:48] or "rtsp_stream"
    return Path(source).stem or "video"


class AppLauncher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Realtime In-Zone Detection Launcher")
        self.geometry("820x760")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TLabel", padding=6, font=("Helvetica", 10))
        style.configure("TButton", padding=6, font=("Helvetica", 10, "bold"))
        style.configure("TEntry", padding=6, font=("Helvetica", 10))
        style.configure("TFrame", padding=10)

        self.params = {}
        self.action_buttons = []

        self.create_menu()
        main_frame = ttk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.create_path_widgets(main_frame)
        self.create_settings_widgets(main_frame)
        self.create_action_buttons(main_frame)
        self.create_output_console(main_frame)

    def create_menu(self):
        menu = tk.Menu(self)
        help_menu = tk.Menu(menu, tearoff=0)
        help_menu.add_command(
            label="About",
            command=lambda: messagebox.showinfo(
                "About",
                "Realtime In-Zone Detection Launcher\n\n"
                "Interactive zone drawing and real-time YOLO video analytics.",
            ),
        )
        self.config(menu=menu)
        menu.add_cascade(label="Help", menu=help_menu)

    def create_path_widgets(self, parent):
        path_frame = ttk.LabelFrame(parent, text="1. File Paths", padding=(10, 5))
        path_frame.pack(fill=tk.X, expand=True, pady=5)
        path_frame.grid_columnconfigure(1, weight=1)

        video_types = [
            ("Video Files", ("*.mp4", "*.avi", "*.mov", "*.mkv")),
            ("All Files", "*.*"),
        ]
        self.add_path_row(
            path_frame,
            "Video / RTSP Source",
            "rtsp_url",
            0,
            "Select Video File",
            video_types,
        )
        self.add_path_row(
            path_frame,
            "Zone Config JSON",
            "zone_configuration_path",
            1,
            "Select Zone Config JSON",
            [("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        self.add_path_row(
            path_frame,
            "Model Weights",
            "weights",
            2,
            "Select Weights File",
            [("PyTorch Models", "*.pt"), ("All Files", "*.*")],
            default_value="yolo12n.pt",
        )

    def create_settings_widgets(self, parent):
        settings_frame = ttk.LabelFrame(
            parent, text="2. Analysis Settings", padding=(10, 5)
        )
        settings_frame.pack(fill=tk.X, expand=True, pady=5)

        left_frame = ttk.Frame(settings_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        self.add_setting_row(left_frame, "Confidence", "confidence_threshold", "0.3", 0)
        self.add_setting_row(left_frame, "IOU Threshold", "iou_threshold", "0.7", 1)
        self.add_setting_row(left_frame, "Device", "device", "cpu", 2, "(cpu / cuda)")
        self.add_setting_row(left_frame, "Display Width", "display_width", "960", 3)
        self.add_setting_row(
            left_frame, "Tracked Classes", "classes", "0", 4, "(space separated, empty=all)"
        )

        right_frame = ttk.Frame(settings_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)
        right_frame.grid_columnconfigure(1, weight=1)

        ttk.Label(right_frame, text="Results Folder").grid(row=0, column=0, sticky="w")
        results_dir_var = tk.StringVar(value=str(BASE_DIR / "results"))
        results_entry = ttk.Entry(right_frame, textvariable=results_dir_var, width=40)
        results_entry.grid(row=0, column=1, sticky="ew")
        browse_results_btn = ttk.Button(
            right_frame, text="Browse...", command=self.browse_results_folder
        )
        browse_results_btn.grid(row=0, column=2, sticky="e", padx=(5, 0))
        self.params["results_directory"] = results_dir_var

        self.add_path_row(
            right_frame,
            "Output Video",
            "output_video_path",
            1,
            "Save Video As...",
            [("MP4 Video", "*.mp4")],
            is_save=True,
            optional=True,
        )
        self.add_path_row(
            right_frame,
            "Output Excel",
            "output_excel_path",
            2,
            "Save Excel As...",
            [("Excel Files", "*.xlsx")],
            is_save=True,
            optional=True,
        )
        self.add_path_row(
            right_frame,
            "Output Heatmap",
            "output_heatmap_path",
            3,
            "Save Heatmap As...",
            [("Image Files", "*.png *.jpg")],
            is_save=True,
            optional=True,
        )

        self.params["enable_heatmap"] = tk.BooleanVar()
        heatmap_check = ttk.Checkbutton(
            right_frame,
            text="Enable Heatmap Generation",
            variable=self.params["enable_heatmap"],
        )
        heatmap_check.grid(row=4, column=0, columnspan=3, sticky="w", pady=5)

    def browse_results_folder(self):
        folder = filedialog.askdirectory(title="Select Results Folder")
        if folder:
            self.params["results_directory"].set(folder)

    def create_action_buttons(self, parent):
        action_frame = ttk.LabelFrame(parent, text="3. Actions", padding=(10, 5))
        action_frame.pack(fill=tk.X, expand=True, pady=10)

        draw_btn = ttk.Button(
            action_frame, text="Draw Zones", command=self.run_draw_zones
        )
        draw_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.action_buttons.append(draw_btn)

        run_btn = ttk.Button(
            action_frame, text="Run Analysis", command=self.run_analysis
        )
        run_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)
        self.action_buttons.append(run_btn)

    def create_output_console(self, parent):
        console_frame = ttk.LabelFrame(parent, text="Console Output", padding=(10, 5))
        console_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.console = tk.Text(
            console_frame,
            wrap=tk.WORD,
            height=15,
            bg="#2d2d2d",
            fg="#cccccc",
            font=("Courier New", 9),
        )
        self.console.pack(fill=tk.BOTH, expand=True)

    def add_path_row(
        self,
        parent,
        label_text,
        param_key,
        row,
        dialog_title,
        filetypes,
        is_save=False,
        optional=False,
        default_value="",
    ):
        ttk.Label(parent, text=label_text).grid(row=row, column=0, sticky="w")
        entry_var = tk.StringVar(value=default_value)
        entry = ttk.Entry(parent, textvariable=entry_var, width=40)
        entry.grid(row=row, column=1, sticky="ew")
        self.params[param_key] = entry_var
        button_text = "Set..." if optional else "Browse..."
        browse_btn = ttk.Button(
            parent,
            text=button_text,
            command=lambda: self.browse_file(entry_var, dialog_title, filetypes, is_save),
        )
        browse_btn.grid(row=row, column=2, sticky="e", padx=(5, 0))

    def add_setting_row(self, parent, label_text, param_key, default_value, row, note=""):
        ttk.Label(parent, text=label_text).grid(row=row, column=0, sticky="w")
        entry_var = tk.StringVar(value=default_value)
        entry = ttk.Entry(parent, textvariable=entry_var)
        entry.grid(row=row, column=1, sticky="ew", padx=5)
        self.params[param_key] = entry_var
        if note:
            ttk.Label(parent, text=note, font=("Helvetica", 8)).grid(
                row=row, column=2, sticky="w"
            )
        parent.grid_columnconfigure(1, weight=1)

    def browse_file(self, entry_var, title, filetypes, is_save):
        path = (
            filedialog.asksaveasfilename(title=title, filetypes=filetypes)
            if is_save
            else filedialog.askopenfilename(title=title, filetypes=filetypes)
        )
        if path:
            entry_var.set(path)

    def set_buttons_state(self, state):
        for btn in self.action_buttons:
            btn.config(state=state)

    def append_console(self, text: str):
        self.console.insert(tk.END, text)
        self.console.see(tk.END)

    def run_command_in_thread(self, command):
        self.set_buttons_state("disabled")
        self.console.delete(1.0, tk.END)
        self.append_console(f"Running command: {' '.join(command)}\n\n")
        thread = threading.Thread(target=self.execute_subprocess, args=(command,), daemon=True)
        thread.start()

    def execute_subprocess(self, command):
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            assert process.stdout is not None
            for line in iter(process.stdout.readline, ""):
                self.after(0, self.append_console, line)
            process.stdout.close()
            return_code = process.wait()
            self.after(
                0,
                self.append_console,
                f"\n--- Process finished with exit code {return_code} ---\n",
            )
        except FileNotFoundError:
            self.after(
                0,
                self.append_console,
                f"\n--- ERROR: Script '{command[1]}' not found. ---\n",
            )
        except Exception as e:
            self.after(0, self.append_console, f"\n--- Unexpected error: {e} ---\n")
        finally:
            self.after(0, self.set_buttons_state, "normal")

    def run_draw_zones(self):
        source_path = self.params["rtsp_url"].get().strip()
        if not source_path:
            messagebox.showerror("Error", "Please select a video file or enter an RTSP URL.")
            return

        results_folder = Path(self.params["results_directory"].get().strip() or (BASE_DIR / "results"))
        results_folder.mkdir(parents=True, exist_ok=True)

        if "://" in source_path:
            zone_path = str(results_folder / f"{_safe_stem(source_path)}_zones.json")
        else:
            zone_path = str(
                Path(source_path).with_name(f"{Path(source_path).stem}_zones.json")
            )

        self.params["zone_configuration_path"].set(zone_path)
        command = [
            sys.executable,
            str(DRAW_ZONES_SCRIPT),
            "--source_path",
            source_path,
            "--zone_configuration_path",
            zone_path,
        ]
        self.run_command_in_thread(command)

    def run_analysis(self):
        required = ["rtsp_url", "zone_configuration_path", "weights"]
        for key in required:
            if not self.params[key].get().strip():
                messagebox.showerror("Error", f"'{key}' is required.")
                return

        try:
            float(self.params["confidence_threshold"].get())
            float(self.params["iou_threshold"].get())
            int(self.params["display_width"].get())
        except ValueError:
            messagebox.showerror(
                "Error", "Confidence, IOU, and Display Width must be numeric."
            )
            return

        source_path = self.params["rtsp_url"].get().strip()
        results_folder = Path(self.params["results_directory"].get().strip() or (BASE_DIR / "results"))
        results_folder.mkdir(parents=True, exist_ok=True)
        filename_stem = _safe_stem(source_path)

        if not self.params["output_video_path"].get().strip():
            self.params["output_video_path"].set(
                str(results_folder / f"{filename_stem}_output.mp4")
            )
        if not self.params["output_excel_path"].get().strip():
            self.params["output_excel_path"].set(
                str(results_folder / f"{filename_stem}_output.xlsx")
            )
        if (
            self.params["enable_heatmap"].get()
            and not self.params["output_heatmap_path"].get().strip()
        ):
            self.params["output_heatmap_path"].set(
                str(results_folder / f"{filename_stem}_heatmap.png")
            )

        command = [sys.executable, str(ANALYTICS_SCRIPT)]

        for key, var in self.params.items():
            value = var.get() if isinstance(var, (tk.StringVar, tk.BooleanVar)) else var
            if isinstance(value, bool):
                if value:
                    command.append(f"--{key}")
            elif isinstance(value, str) and value.strip():
                if key == "classes":
                    command.append(f"--{key}")
                    command.extend(value.split())
                else:
                    command.append(f"--{key}")
                    command.append(value.strip())

        self.run_command_in_thread(command)


if __name__ == "__main__":
    required_files = [DRAW_ZONES_SCRIPT, ANALYTICS_SCRIPT]
    missing = [p.name for p in required_files if not p.exists()]
    if missing:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Missing Files", f"Missing required scripts:\n{', '.join(missing)}"
        )
    else:
        app = AppLauncher()
        app.mainloop()
