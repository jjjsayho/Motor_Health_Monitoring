import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from pathlib import Path

from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk
)

from src.diagnosis import DiagnosisEngine
from src.visualization import create_diagnostic_figure


class DiagnosticToolbar(NavigationToolbar2Tk):

    toolitems = tuple(
        item
        for item in NavigationToolbar2Tk.toolitems
        if item[0] != "Subplots"
    )

class MotorHealthApp:

    # 1. Initialize GUI
    def __init__(self, root):

        self.root = root

        self.root.title("Motor Health Monitoring System")
        self.root.geometry("1280x850")
        self.root.minsize(1000, 500)

        self.engine = None
        self.result = None
        self.figure = None
        self.canvas = None
        self.toolbar = None

        self.file_path = tk.StringVar()
        self.status = tk.StringVar(value="Ready")

        self.build_layout()

        # Clear old results when input path changes
        self.file_path.trace_add(
            "write",
            self.on_path_changed
        )

    # 2. Build main layout
    def build_layout(self):

        container = ttk.Frame(self.root, padding=15)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Motor Health Monitoring",
            font=("Segoe UI", 22, "bold")
        ).pack(anchor="w")

        ttk.Label(
            container,
            text="Three-phase Current-based AI Fault Diagnosis",
            font=("Segoe UI", 11)
        ).pack(anchor="w", pady=(0, 15))

        # File selection area
        file_frame = ttk.Frame(container)
        file_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            file_frame,
            text="CSV File:"
        ).pack(side="left", padx=(0, 5))

        self.file_entry = ttk.Entry(
            file_frame,
            textvariable=self.file_path
        )

        self.file_entry.pack(
            side="left",
            fill="x",
            expand=True,
            padx=5
        )

        self.browse_button = ttk.Button(
            file_frame,
            text="Browse",
            command=self.browse_file
        )
        self.browse_button.pack(side="left", padx=5)

        self.diagnose_button = ttk.Button(
            file_frame,
            text="Diagnose",
            command=self.run_diagnosis
        )
        self.diagnose_button.pack(side="left")

        # Status bar
        status_frame = ttk.Frame(container)
        status_frame.pack(side="bottom", fill="x")

        ttk.Separator(status_frame).pack(
            fill="x",
            pady=10
        )

        ttk.Label(
            status_frame,
            textvariable=self.status
        ).pack(anchor="w")

        # Main content area
        content = ttk.Frame(container)
        content.pack(fill="both", expand=True)

        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)

        # Left panel
        result_outer = ttk.LabelFrame(
            content,
            text="Diagnosis Results",
            padding=5
        )

        result_outer.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        result_outer.columnconfigure(0, weight=1)
        result_outer.rowconfigure(0, weight=1)

        background = (
            ttk.Style().lookup("TFrame", "background")
            or self.root.cget("background")
        )

        self.result_canvas = tk.Canvas(
            result_outer,
            highlightthickness=0,
            background=background,
            width=350,
            height=1
        )

        self.result_canvas.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        self.result_scrollbar = ttk.Scrollbar(
            result_outer,
            orient="vertical",
            command=self.result_canvas.yview
        )

        self.result_scrollbar.grid(
            row=0,
            column=1,
            sticky="ns"
        )

        self.result_canvas.configure(
            yscrollcommand=self.result_scrollbar.set
        )

        self.result_frame = ttk.Frame(
            self.result_canvas,
            padding=5
        )

        self.result_window = self.result_canvas.create_window(
            (0, 0),
            window=self.result_frame,
            anchor="nw"
        )

        self.result_frame.bind(
            "<Configure>",
            self.update_scroll_region
        )

        self.result_canvas.bind(
            "<Configure>",
            self.resize_result_frame
        )

        self.root.bind(
            "<MouseWheel>",
            self.scroll_results,
            add="+"
        )

        self.build_result_panel()

        self.result_frame.update_idletasks()

        content.columnconfigure(
            0,
            minsize=max(
                350,
                self.result_frame.winfo_reqwidth() + 35
            )
        )

        # Right panel
        self.graph_frame = ttk.LabelFrame(
            content,
            text="Diagnostic Graphs",
            padding=10
        )

        self.graph_frame.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        # Graph control area
        graph_controls = ttk.Frame(self.graph_frame)
        graph_controls.pack(fill="x", pady=(0, 5))

        self.save_button = ttk.Button(
            graph_controls,
            text="Save Graph",
            command=self.save_graph,
            state="disabled"
        )

        self.save_button.pack(side="right")

        # Graph display area
        self.graph_area = ttk.Frame(self.graph_frame)

        self.graph_area.pack(
            fill="both",
            expand=True
        )

        ttk.Label(
            self.graph_area,
            text="Graphs will appear here"
        ).pack(expand=True)

    # 3. Update scroll region
    def update_scroll_region(self, event=None):

        self.result_canvas.configure(
            scrollregion=self.result_canvas.bbox("all")
        )

    # 4. Resize inner result frame
    def resize_result_frame(self, event):

        self.result_canvas.itemconfigure(
            self.result_window,
            width=event.width
        )

    # 5. Handle mouse wheel
    def scroll_results(self, event):

        canvas = self.result_canvas

        x = canvas.winfo_rootx()
        y = canvas.winfo_rooty()

        inside = (
            x <= event.x_root < x + canvas.winfo_width()
            and
            y <= event.y_root < y + canvas.winfo_height()
        )

        if inside and event.delta:

            units = int(-event.delta / 120)

            if units == 0:
                units = -1 if event.delta > 0 else 1

            canvas.yview_scroll(units, "units")

    # 6. Build result panel
    def build_result_panel(self):

        # AI diagnosis
        ai_frame = ttk.LabelFrame(
            self.result_frame,
            text="AI Diagnosis",
            padding=8
        )
        ai_frame.pack(fill="x", pady=(0, 8))

        self.ai_status_label = ttk.Label(
            ai_frame,
            text="Not diagnosed",
            font=("Segoe UI", 18, "bold")
        )
        self.ai_status_label.pack(anchor="w")

        self.ai_info = tk.StringVar(
            value="Model: LR Balanced\n"
                  "Fault score: -\n"
                  "Threshold: -"
        )

        ttk.Label(
            ai_frame,
            textvariable=self.ai_info,
            justify="left"
        ).pack(anchor="w", pady=(5, 0))

        # RMS baseline
        rms_frame = ttk.LabelFrame(
            self.result_frame,
            text="RMS Baseline",
            padding=8
        )
        rms_frame.pack(fill="x", pady=(0, 8))

        self.rms_status_label = ttk.Label(
            rms_frame,
            text="Not diagnosed",
            font=("Segoe UI", 13, "bold")
        )
        self.rms_status_label.pack(anchor="w")

        self.rms_info = tk.StringVar(
            value="Mean RMS: -\n"
                  "Threshold: -\n"
                  "Model agreement: -"
        )

        ttk.Label(
            rms_frame,
            textvariable=self.rms_info,
            justify="left"
        ).pack(anchor="w", pady=(5, 0))

        # Key features
        feature_frame = ttk.LabelFrame(
            self.result_frame,
            text="Key Features",
            padding=8
        )
        feature_frame.pack(fill="x", pady=(0, 8))

        self.feature_vars = {}

        feature_items = [
            ("rms_R", "RMS R"),
            ("rms_S", "RMS S"),
            ("rms_T", "RMS T"),
            ("mean_rms", "Mean RMS"),
            ("rms_deviation", "RMS deviation (%)"),
            ("dominant_freq", "Dominant frequency (Hz)"),
            ("band_60_power_ratio", "60 Hz band ratio (%)"),
            ("odd_harmonic_power_ratio", "Odd harmonic ratio (%)")
        ]

        feature_frame.columnconfigure(1, weight=1)

        for row, (key, name) in enumerate(feature_items):

            variable = tk.StringVar(value="-")
            self.feature_vars[key] = variable

            ttk.Label(
                feature_frame,
                text=name
            ).grid(
                row=row,
                column=0,
                sticky="w",
                pady=2
            )

            ttk.Label(
                feature_frame,
                textvariable=variable
            ).grid(
                row=row,
                column=1,
                sticky="e",
                padx=(10, 0),
                pady=2
            )

        ttk.Label(
            feature_frame,
            text="Current: original recorded scale",
            foreground="gray"
        ).grid(
            row=len(feature_items),
            column=0,
            columnspan=2,
            sticky="w",
            pady=(5, 0)
        )

        # Processing time
        timing_frame = ttk.LabelFrame(
            self.result_frame,
            text="Processing Time",
            padding=8
        )
        timing_frame.pack(fill="x")

        self.timing_info = tk.StringVar(
            value="Model loading: -\n"
                  "Diagnosis time: -"
        )

        ttk.Label(
            timing_frame,
            textvariable=self.timing_info,
            justify="left"
        ).pack(anchor="w")

    # 7. Select input CSV
    def browse_file(self):

        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select Motor Current CSV",
            filetypes=[
                ("CSV files", "*.csv"),
                ("All files", "*.*")
            ]
        )

        if path:

            self.file_path.set(path)

            self.status.set(
                f"Selected: {Path(path).name}"
            )

    # 8. Handle input path changes
    def on_path_changed(self, *args):

        self.clear_results()
        self.status.set("Ready for diagnosis")

        # 9. Clear previous graphs
    def clear_graph(self):

        # Clear the figure before destroying the toolbar.
        # This prevents Matplotlib from accessing deleted Tkinter widgets.
        if self.figure is not None:
            self.figure.clear()

        # Remove the previous canvas, toolbar and placeholder.
        for widget in self.graph_area.winfo_children():
            widget.destroy()

        self.figure = None
        self.canvas = None
        self.toolbar = None

        self.save_button.configure(state="disabled")

        ttk.Label(
            self.graph_area,
            text="Graphs will appear here"
        ).pack(expand=True)

    # 10. Clear previous results
    def clear_results(self):

        self.result = None

        self.ai_status_label.configure(
            text="Not diagnosed",
            foreground="gray"
        )

        self.rms_status_label.configure(
            text="Not diagnosed",
            foreground="gray"
        )

        self.ai_info.set(
            "Model: LR Balanced\n"
            "Fault score: -\n"
            "Threshold: -"
        )

        self.rms_info.set(
            "Mean RMS: -\n"
            "Threshold: -\n"
            "Model agreement: -"
        )

        for variable in self.feature_vars.values():
            variable.set("-")

        self.timing_info.set(
            "Model loading: -\n"
            "Diagnosis time: -"
        )

        self.result_canvas.yview_moveto(0)

        self.clear_graph()

    # 11. Execute diagnosis
    def run_diagnosis(self):

        path = self.file_path.get().strip().strip('"')

        self.clear_results()

        if not path:

            self.status.set("No CSV file selected")

            messagebox.showwarning(
                "Input Required",
                "Please select a CSV file.",
                parent=self.root
            )

            return

        self.diagnose_button.configure(state="disabled")
        self.browse_button.configure(state="disabled")
        self.file_entry.configure(state="disabled")

        self.status.set("Running diagnosis...")
        self.root.update_idletasks()

        try:

            # Load models only once
            if self.engine is None:

                self.status.set("Loading models...")
                self.root.update_idletasks()

                self.engine = DiagnosisEngine()

            # Diagnose selected CSV
            self.result = self.engine.diagnose(path)

            # Display numerical results
            self.display_result(self.result)

            # Display diagnostic graphs
            self.status.set("Generating graphs...")
            self.root.update_idletasks()

            self.display_graph(self.result)

            self.status.set(
                f"Diagnosis complete: "
                f"{self.result['file_name']}"
            )

        except Exception as error:

            self.clear_results()
            self.status.set("Diagnosis failed")

            messagebox.showerror(
                "Diagnosis Error",
                str(error),
                parent=self.root
            )

        finally:

            self.diagnose_button.configure(state="normal")
            self.browse_button.configure(state="normal")
            self.file_entry.configure(state="normal")

    # 12. Display diagnosis results
    def display_result(self, result):

        lr = result["lr_result"]
        rms = result["rms_result"]
        features = result["features"]
        timing = result["timing"]

        ai_color = (
            "#C62828"
            if lr["prediction"] == 1
            else "#218739"
        )

        self.ai_status_label.configure(
            text=lr["status"].upper(),
            foreground=ai_color
        )

        self.ai_info.set(
            f"Model: {lr['model']}\n"
            f"Fault score: {lr['score']:.6f}\n"
            f"Threshold: {lr['threshold']:.6f}"
        )

        rms_color = (
            "#C62828"
            if rms["prediction"] == 1
            else "#218739"
        )

        self.rms_status_label.configure(
            text=rms["status"],
            foreground=rms_color
        )

        agreement = (
            "Yes"
            if result["model_agreement"]
            else "No"
        )

        self.rms_info.set(
            f"Mean RMS: {rms['mean_rms']:.6f}\n"
            f"Threshold: {rms['threshold']:.6f}\n"
            f"Model agreement: {agreement}"
        )

        for key, variable in self.feature_vars.items():

            variable.set(
                f"{features[key]:.6f}"
            )

        self.timing_info.set(
            f"Initial model loading: "
            f"{self.engine.model_loading_time_s * 1000:.3f} ms\n"
            f"Diagnosis time: "
            f"{timing['total_diagnosis_s'] * 1000:.3f} ms"
        )

    # 13. Display diagnostic graphs
    def display_graph(self, result):

        self.clear_graph()

        for widget in self.graph_area.winfo_children():
            widget.destroy()

        # Reuse existing visualization module
        self.figure = create_diagnostic_figure(result)

        # Embed Matplotlib figure in Tkinter
        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=self.graph_area
        )

        self.toolbar = DiagnosticToolbar(
            self.canvas,
            self.graph_area,
            pack_toolbar=False
        )

        self.toolbar.update()

        self.toolbar.pack(
            side="bottom",
            fill="x"
        )

        # Display figure
        self.canvas.get_tk_widget().pack(
            side="top",
            fill="both",
            expand=True
        )

        self.canvas.draw()

        self.save_button.configure(state="normal")

    # 14. Save diagnostic graphs
    def save_graph(self):

        if self.figure is None or self.result is None:
            return

        default_name = (
            Path(self.result["file_name"]).stem
            + "_diagnosis.png"
        )

        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save Diagnostic Graph",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[
                ("PNG image", "*.png")
            ]
        )

        if not path:
            return

        try:

            self.figure.savefig(
                path,
                dpi=150
            )

            self.status.set(
                f"Graph saved: {Path(path).name}"
            )

            messagebox.showinfo(
                "Save Complete",
                "Diagnostic graph saved successfully.",
                parent=self.root
            )

        except Exception as error:

            self.status.set("Graph saving failed")

            messagebox.showerror(
                "Save Error",
                str(error),
                parent=self.root
            )


# 15. Program entry point
def main():

    root = tk.Tk()
    app = MotorHealthApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()