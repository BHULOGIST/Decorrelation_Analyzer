import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import os

# To preserve geospatial metadata accurately, we import rasterio
try:
    import rasterio
    from rasterio.transform import Affine
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# CRITICAL REQUIREMENT 2: Allow loading massive TIFF files (prevent DecompressionBombError)
Image.MAX_IMAGE_PIXELS = None

class SentinelAnalyzerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        
        # PERSONALIZATION: Custom Window Title
        self.title("Sentinel-2 Decorrelation Analyzer - Made by Utkarsh Sharma")
        self.geometry("1450x900")
        self.configure(bg="#f0f0f0")
        
        self.filepaths = {}
        self.raw_bands = None  
        self.rgb_original = None
        self.rgb_decorr = None
        self.current_step = 1 # Tracks downsampling step for GeoTIFF transforms

        self.setup_ui()
        if not HAS_RASTERIO:
            self.log("WARNING: 'rasterio' not found. You will not be able to save GeoTIFFs.")
            self.log("Run 'pip install rasterio' in your terminal.")
        
    def setup_ui(self):
        # Main layout: Sidebar (Left) and Display (Right)
        self.sidebar = ttk.Frame(self, width=330, padding=10)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)
        
        self.display_frame = ttk.Frame(self, padding=10)
        self.display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # --- SIDEBAR COMPONENTS ---
        ttk.Label(self.sidebar, text="1. Data Management", font=("Arial", 11, "bold")).pack(pady=(0, 5))
        
        self.btn_load = ttk.Button(self.sidebar, text="Load .tiff / .tif Files", command=self.load_files)
        self.btn_load.pack(fill=tk.X, pady=2)
        
        self.listbox = tk.Listbox(self.sidebar, height=6, selectmode=tk.EXTENDED)
        self.listbox.pack(fill=tk.X, pady=2)
        
        ttk.Label(self.sidebar, text="2. Band Assignment", font=("Arial", 11, "bold")).pack(pady=(10, 5))
        
        self.cb_red = self.create_combobox("Red Channel:")
        self.cb_green = self.create_combobox("Green Channel:")
        self.cb_blue = self.create_combobox("Blue Channel:")
        
        ttk.Separator(self.sidebar, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        
        ttk.Label(self.sidebar, text="3. Processing & Export", font=("Arial", 11, "bold")).pack(pady=(0, 5))
        
        self.btn_gen_rgb = ttk.Button(self.sidebar, text="Generate RGB View", command=self.start_generate_rgb)
        self.btn_gen_rgb.pack(fill=tk.X, pady=2)
        
        self.btn_save_rgb = ttk.Button(self.sidebar, text="💾 Save Original RGB as GeoTIFF", command=lambda: self.save_geotiff(self.rgb_original, "Original_RGB.tif"))
        self.btn_save_rgb.pack(fill=tk.X, pady=(2, 10))
        
        self.btn_decorr = ttk.Button(self.sidebar, text="Apply Decorrelation Stretch", command=self.start_decorrelation)
        self.btn_decorr.pack(fill=tk.X, pady=2)

        self.btn_save_decorr = ttk.Button(self.sidebar, text="💾 Save Decorrelated as GeoTIFF", command=lambda: self.save_geotiff(self.rgb_decorr, "Decorrelated_RGB.tif"))
        self.btn_save_decorr.pack(fill=tk.X, pady=2)
        
        ttk.Label(self.sidebar, text="Status Log", font=("Arial", 11, "bold")).pack(pady=(10, 5))
        self.log_text = tk.Text(self.sidebar, height=8, state=tk.DISABLED, bg="#ffffff", font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=2)
        
        # PERSONALIZATION: Custom Label
        footer_label = tk.Label(self.sidebar, text="Made by Utkarsh Sharma", font=("Arial", 11, "italic"), fg="#555555")
        footer_label.pack(side=tk.BOTTOM, pady=5)
        
        # --- MATPLOTLIB DISPLAY ---
        self.fig = plt.Figure(figsize=(10, 8), dpi=100)
        self.fig.patch.set_facecolor('#f0f0f0')
        
        self.ax_orig_img = self.fig.add_subplot(2, 2, 1)
        self.ax_decorr_img = self.fig.add_subplot(2, 2, 2)
        self.ax_orig_scatter = self.fig.add_subplot(2, 2, 3, projection='3d')
        self.ax_decorr_scatter = self.fig.add_subplot(2, 2, 4, projection='3d')
        
        self.reset_axes()
        self.fig.tight_layout()
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.display_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def create_combobox(self, label_text):
        frame = ttk.Frame(self.sidebar)
        frame.pack(fill=tk.X, pady=2)
        ttk.Label(frame, text=label_text, width=15).pack(side=tk.LEFT)
        cb = ttk.Combobox(frame, state="readonly")
        cb.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        return cb

    def log(self, message):
        self.after(0, self._log, message)
        
    def _log(self, message):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def reset_axes(self):
        for ax, title in zip(
            [self.ax_orig_img, self.ax_decorr_img, self.ax_orig_scatter, self.ax_decorr_scatter],
            ["Original RGB Composite", "Decorrelation Enhanced RGB", "Original Color Space", "Decorrelated Color Space"]
        ):
            ax.clear()
            ax.set_title(title)
            if '3d' not in ax.name:
                ax.axis('off')
        
    def load_files(self):
        files = filedialog.askopenfilenames(
            title="Select Sentinel-2 TIFF Files",
            filetypes=[("TIFF Files", "*.tif *.tiff")]
        )
        if files:
            for f in files:
                filename = os.path.basename(f)
                if filename not in self.filepaths:
                    self.filepaths[filename] = f
                    self.listbox.insert(tk.END, filename)
            
            filenames = list(self.filepaths.keys())
            self.cb_red['values'] = filenames
            self.cb_green['values'] = filenames
            self.cb_blue['values'] = filenames
            self.log(f"Loaded {len(files)} new files.")

    def read_band(self, filepath):
        self.log(f"Reading {os.path.basename(filepath)}...")
        img = Image.open(filepath)
        arr = np.array(img, dtype=np.float32)
        
        max_dim = 2000
        h, w = arr.shape
        self.current_step = 1
        
        if h > max_dim or w > max_dim:
            self.current_step = max(h // max_dim, w // max_dim)
            arr = arr[::self.current_step, ::self.current_step]
            self.log(f"Subsampled (Factor: {self.current_step}x) for performance.")
            
        return arr

    def robust_percentile_stretch(self, band):
        valid_data = band[band > 0] 
        if len(valid_data) == 0:
            return np.zeros_like(band, dtype=np.uint8)
            
        p2, p98 = np.percentile(valid_data, (2, 98))
        diff = p98 - p2 if (p98 - p2) != 0 else 1e-6
        
        stretched = np.clip((band - p2) / diff, 0, 1) * 255.0
        stretched[band == 0] = 0 
        
        return stretched.astype(np.uint8)

    def start_generate_rgb(self):
        r_sel, g_sel, b_sel = self.cb_red.get(), self.cb_green.get(), self.cb_blue.get()
        if not (r_sel and g_sel and b_sel):
            self.log("ERROR: Please assign all three bands.")
            return
        threading.Thread(target=self.process_rgb, args=(r_sel, g_sel, b_sel), daemon=True).start()

    def process_rgb(self, r_sel, g_sel, b_sel):
        try:
            self.log("--- Generating Original RGB ---")
            r_arr = self.read_band(self.filepaths[r_sel])
            g_arr = self.read_band(self.filepaths[g_sel])
            b_arr = self.read_band(self.filepaths[b_sel])
            
            self.raw_bands = (r_arr, g_arr, b_arr)
            
            self.log("Applying robust percentile stretch...")
            self.rgb_original = np.dstack((
                self.robust_percentile_stretch(r_arr),
                self.robust_percentile_stretch(g_arr),
                self.robust_percentile_stretch(b_arr)
            ))
            
            self.log("Plotting Original RGB...")
            self.after(0, self.plot_original)
            self.log("Done.")
        except Exception as e:
            self.log(f"ERROR: {str(e)}")

    def start_decorrelation(self):
        if self.raw_bands is None:
            self.log("ERROR: Please generate the Original RGB first.")
            return
        threading.Thread(target=self.process_decorrelation, daemon=True).start()

    def process_decorrelation(self):
        try:
            self.log("--- Applying Decorrelation Stretch ---")
            r, g, b = self.raw_bands
            shape = r.shape
            
            data = np.vstack((r.flatten(), g.flatten(), b.flatten())).astype(np.float32)
            valid_mask = (data[0] > 0) | (data[1] > 0) | (data[2] > 0)
            valid_data = data[:, valid_mask]
            
            if valid_data.shape[1] < 10:
                self.log("ERROR: Not enough valid data to compute PCA.")
                return

            self.log("Computing Covariance & PCA...")
            cov = np.cov(valid_data)
            evals, evecs = np.linalg.eigh(cov)
            
            stretch_matrix = np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-5)))
            transform = np.dot(evecs, np.dot(stretch_matrix, evecs.T))
            
            self.log("Transforming data...")
            transformed_data = np.dot(transform, data - np.mean(valid_data, axis=1, keepdims=True))
            
            r_decorr, g_decorr, b_decorr = [transformed_data[i, :].reshape(shape) for i in range(3)]
            
            for band_decorr in (r_decorr, g_decorr, b_decorr):
                band_decorr[~valid_mask.reshape(shape)] = 0
            
            self.log("Re-applying robust stretch to new components...")
            self.rgb_decorr = np.dstack((
                self.robust_percentile_stretch(r_decorr),
                self.robust_percentile_stretch(g_decorr),
                self.robust_percentile_stretch(b_decorr)
            ))
            
            self.log("Plotting Decorrelated RGB...")
            self.after(0, self.plot_decorr)
            self.log("Done.")
        except Exception as e:
            self.log(f"ERROR: {str(e)}")

    # --- NEW FEATURE: SAVE TO GEOTIFF ---
    def save_geotiff(self, image_array, default_name):
        if not HAS_RASTERIO:
            self.log("ERROR: Cannot save. Please run 'pip install rasterio'")
            return
            
        if image_array is None:
            self.log("ERROR: No image to save. Generate it first.")
            return
            
        out_path = filedialog.asksaveasfilename(
            defaultextension=".tif",
            initialfile=default_name,
            filetypes=[("TIFF Files", "*.tif *.tiff")],
            title="Save GeoTIFF"
        )
        
        if not out_path:
            return

        try:
            self.log(f"Saving {os.path.basename(out_path)}...")
            
            # Read geospatial metadata from the loaded Red Band
            ref_path = self.filepaths[self.cb_red.get()]
            with rasterio.open(ref_path) as src:
                meta = src.meta.copy()
            
            h, w, bands = image_array.shape
            
            # Fix the GeoTransform if the image was subsampled during loading
            transform = meta['transform']
            if self.current_step > 1:
                transform = transform * Affine.scale(self.current_step, self.current_step)
            
            # Update metadata to reflect 3-band, 8-bit RGB image
            meta.update({
                'count': bands,          # 3 bands (RGB)
                'dtype': 'uint8',        # 0-255 scaling
                'height': h,
                'width': w,
                'transform': transform,  # Adjusted pixel footprint
                'nodata': 0              # Black borders remain nodata
            })
            
            # Write to disk (Rasterio expects data as [Bands, Height, Width])
            with rasterio.open(out_path, 'w', **meta) as dst:
                for i in range(bands):
                    dst.write(image_array[:, :, i], i + 1)
                    
            self.log("✅ Save complete! Metadata preserved.")
        except Exception as e:
            self.log(f"ERROR saving file: {str(e)}")

    def plot_scatter(self, ax, rgb_image, title):
        ax.clear()
        r, g, b = [rgb_image[:,:,i].flatten() for i in range(3)]
        
        valid = (r > 0) | (g > 0) | (b > 0)
        r, g, b = r[valid], g[valid], b[valid]
        
        n_samples = min(1000, len(r))
        if n_samples > 0:
            indices = np.random.choice(len(r), n_samples, replace=False)
            rs, gs, bs = r[indices], g[indices], b[indices]
            colors = np.vstack((rs, gs, bs)).T / 255.0
            ax.scatter(rs, gs, bs, c=colors, marker='o', s=15, alpha=0.8)
            
        ax.set_title(title)
        ax.set_xlabel('R'), ax.set_ylabel('G'), ax.set_zlabel('B')
        ax.set_xlim(0, 255), ax.set_ylim(0, 255), ax.set_zlim(0, 255)

    def plot_original(self):
        self.ax_orig_img.clear()
        self.ax_orig_img.imshow(self.rgb_original)
        self.ax_orig_img.set_title("Original RGB Composite")
        self.ax_orig_img.axis('off')
        self.plot_scatter(self.ax_orig_scatter, self.rgb_original, "Original Color Space")
        self.fig.tight_layout()
        self.canvas.draw()

    def plot_decorr(self):
        self.ax_decorr_img.clear()
        self.ax_decorr_img.imshow(self.rgb_decorr)
        self.ax_decorr_img.set_title("Decorrelation Enhanced RGB")
        self.ax_decorr_img.axis('off')
        self.plot_scatter(self.ax_decorr_scatter, self.rgb_decorr, "Decorrelated Color Space")
        self.fig.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    app = SentinelAnalyzerApp()
    app.mainloop()