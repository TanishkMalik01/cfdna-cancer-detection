# 🚀 How to Run this Project in Google Colab

You can run the entire cfDNA cancer detection project in **Google Colab** with free GPU/TPU acceleration and zero local installation.

---

## ⚡ Method 1: Upload the Jupyter Notebook (Recommended — 2 Minutes)

1. Open **[Google Colab](https://colab.research.google.com)** in your browser.
2. Click **File** → **Upload notebook** (or click the **Upload** tab on the popup).
3. Click **Browse** and select this file from your computer:
   ```
   cfDNA_Cancer_Detection_Notebook.ipynb
   ```
   *(Located in `/home/tanishk/.gemini/antigravity/scratch/cfdna_cancer_detection/`)*
4. (Optional) In Colab, click **Runtime** → **Change runtime type** → select **T4 GPU** for faster training.
5. Click **Runtime** → **Run all** (or press `Ctrl + F9`).

The notebook will:
- ✅ Auto-install all libraries (`xgboost`, `shap`, `streamlit`, etc.)
- ✅ Generate the 300-sample × 5,000-feature genomic dataset
- ✅ Train and cross-validate all 4 binary and 4 multiclass models
- ✅ Render ROC curves, Confusion Matrices, and SHAP beeswarm plots
- ✅ Run real-time patient diagnosis with Top-3 tissue-of-origin probabilities

---

## 🌐 Method 2: Running the Interactive Streamlit Web App in Colab

To view the full interactive dashboard inside Colab:

1. In the final cell of the notebook (**Cell 11**), run:
   ```python
   # Install Cloudflare Tunnel (100% reliable, zero JavaScript drop errors, no password)
   !wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
   !dpkg -i cloudflared-linux-amd64.deb >/dev/null 2>&1

   # Launch Streamlit in background
   !streamlit run app/streamlit_app.py --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false >/dev/null 2>&1 &

   # Expose via Cloudflare
   !cloudflared tunnel --url http://localhost:8501
   ```
2. Cloudflare will print a secure URL like:
   ```
   https://random-name.trycloudflare.com
   ```
3. Click the link and the dashboard opens immediately with complete styles, interactive risk dials, and no module loading errors!

> **Why did Localtunnel (`loca.lt`) fail?**
> Localtunnel often drops Streamlit's dynamically imported JavaScript ES modules (e.g. `useMenuTrigger.*.js` and `value.*.js`) or blocks websockets, producing `TypeError: error loading dynamically imported module`. Cloudflare Tunnel fixes this completely.

---

## 📁 Files Included for Colab:
- **`cfDNA_Cancer_Detection_Notebook.ipynb`**: Complete Jupyter notebook ready to upload directly to Colab.
- **`cfDNA_Cancer_Detection_Colab.py`**: Python script alternative with `# %%` cell markers (Colab can also open this directly).
