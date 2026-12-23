# Probabilitas Lab — Diskrit & Kontinu (301240037)

Aplikasi web interaktif berbasis **Python Flask** untuk menghitung, memvisualisasikan, dan mensimulasikan **8 distribusi probabilitas** (4 Diskrit & 4 Kontinu):
- **Diskrit**: Binomial, Geometrik, Hypergeometrik, Poisson
- **Kontinu**: Uniform, Normal (Z), Gamma, Beta

Dilengkapi dengan:
- Form input dinamis per distribusi
- Otomatis generate rumus LaTeX (MathJax) & solusi step-by-step beranimasi
- Grafik PMF/PDF teoritis, CDF kumulatif, dan simulasi Monte Carlo berjalan (histogram)
- Integrasi AI (Gemini API) untuk merangkum hasil dan membuat soal studi kasus baru
- Siap deploy ke **Vercel**

## Cara Menjalankan Lokal (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
$env:GEMINI_API_KEY="ISI_API_KEY_GEMINI_KAMU"
python app.py
```
Buka browser di `http://127.0.0.1:5000`.

## Cara Deploy ke Vercel
1. Push folder ini ke repositori GitHub.
2. Import repositori di dashboard Vercel.
3. Tambahkan Environment Variable `GEMINI_API_KEY` di *Settings → Environment Variables*.
4. Klik **Deploy**.
