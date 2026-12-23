import os
import math
import numpy as np
import requests
from scipy import stats
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Konfigurasi AI Groq (Set GROQ_API_KEY di Environment Variable lokal / Vercel)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_SEED = 301240037


def safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val, default=0):
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/calculate", methods=["POST"])
def calculate():
    data = request.get_json() or {}
    dist = data.get("distribution", "binomial")
    params = data.get("params", {})
    n_sim = max(100, min(5000, safe_int(data.get("n_sim", 1000), 1000)))

    rng = np.random.default_rng(DEFAULT_SEED)
    result = {}

    try:
        # ================= DISKRIT =================
        if dist == "binomial":
            n = max(1, safe_int(params.get("n", 6), 6))
            p = max(0.0001, min(0.9999, safe_float(params.get("p", 0.25), 0.25)))
            x = max(0, min(n, safe_int(params.get("x", 2), 2)))

            comb = math.comb(n, x)
            prob_eq = stats.binom.pmf(x, n, p)
            prob_le = stats.binom.cdf(x, n, p)
            prob_ge = 1.0 - stats.binom.cdf(x - 1, n, p) if x > 0 else 1.0
            mean = n * p
            var = n * p * (1 - p)
            std = math.sqrt(var)

            xs = list(range(0, n + 1))
            pmf = [round(float(stats.binom.pmf(k, n, p)), 6) for k in xs]
            cdf = [round(float(stats.binom.cdf(k, n, p)), 6) for k in xs]
            sim = rng.binomial(n, p, n_sim).tolist()

            steps = [
                f"Diketahui parameter percobaan Binomial: $n = {n}$, $p = {p}$, $q = 1-p = {1-p:.4f}$, dan target $x = {x}$.",
                f"Rumus PMF Binomial: $P(X=x) = \\binom{{n}}{{x}} p^x (1-p)^{{n-x}}$.",
                f"Hitung nilai kombinasi: $\\binom{{{n}}}{{{x}}} = \\frac{{{n}!}}{{{x}!({n-x})!}} = {comb}$.",
                f"Hitung probabilitas sukses & gagal: $({p})^{{{x}}} = {p**x:.6f}$ dan $({1-p:.4f})^{{{n-x}}} = {(1-p)**(n-x):.6f}$.",
                f"Kalikan seluruh komponen: $P(X={x}) = {comb} \\times {p**x:.6f} \\times {(1-p)**(n-x):.6f} = {prob_eq:.6f}$.",
                f"Nilai ekspektasi dan varians: $\\mu = np = {mean:.4f}$, $\\sigma^2 = np(1-p) = {var:.4f}$, $\\sigma = {std:.4f}$."
            ]

            result = {
                "title": "Distribusi Binomial",
                "category": "Diskrit",
                "formula_latex": r"P(X=x) = \binom{n}{x} p^x (1-p)^{n-x}",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"P(X = {x})": round(float(prob_eq), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": xs, "primary": pmf, "cdf": cdf, "target_idx": x, "type": "bar"},
                "simulation": sim
            }

        elif dist == "geometrik":
            p = max(0.0001, min(0.9999, safe_float(params.get("p", 0.3), 0.3)))
            x = max(1, safe_int(params.get("x", 3), 3))

            prob_eq = stats.geom.pmf(x, p)
            prob_le = stats.geom.cdf(x, p)
            prob_ge = 1.0 - stats.geom.cdf(x - 1, p) if x > 1 else 1.0
            mean = 1 / p
            var = (1 - p) / (p ** 2)
            std = math.sqrt(var)

            max_x = max(x + 6, int(mean * 3), 12)
            xs = list(range(1, max_x + 1))
            pmf = [round(float(stats.geom.pmf(k, p)), 6) for k in xs]
            cdf = [round(float(stats.geom.cdf(k, p)), 6) for k in xs]
            sim = rng.geometric(p, n_sim).tolist()

            steps = [
                f"Diketahui percobaan Geometrik (sukses pertama pada percobaan ke-$x$): $p = {p}$, $q = {1-p:.4f}$, $x = {x}$.",
                f"Rumus PMF Geometrik: $P(X=x) = (1-p)^{{x-1}} p$.",
                f"Substitusi nilai: $P(X={x}) = ({1-p:.4f})^{{{x-1}}} \\times {p}$.",
                f"Hitung pangkat: $({1-p:.4f})^{{{x-1}}} = {(1-p)**(x-1):.6f}$.",
                f"Hasil akhir: $P(X={x}) = {(1-p)**(x-1):.6f} \\times {p} = {prob_eq:.6f}$.",
                f"Ekspektasi: $\\mu = 1/p = {mean:.4f}$, Varians: $\\sigma^2 = (1-p)/p^2 = {var:.4f}$."
            ]

            result = {
                "title": "Distribusi Geometrik",
                "category": "Diskrit",
                "formula_latex": r"P(X=x) = (1-p)^{x-1} p",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"P(X = {x})": round(float(prob_eq), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": xs, "primary": pmf, "cdf": cdf, "target_idx": x - 1, "type": "bar"},
                "simulation": sim
            }

        elif dist == "hypergeometrik":
            N = max(2, safe_int(params.get("N", 20), 20))
            S = max(0, min(N, safe_int(params.get("S", 8), 8)))
            n = max(1, min(N, safe_int(params.get("n", 5), 5)))
            x_min = max(0, n - (N - S))
            x_max = min(n, S)
            x = max(x_min, min(x_max, safe_int(params.get("x", 3), 3)))

            c1 = math.comb(S, x)
            c2 = math.comb(N - S, n - x)
            c_tot = math.comb(N, n)
            prob_eq = stats.hypergeom.pmf(x, N, S, n)
            prob_le = stats.hypergeom.cdf(x, N, S, n)
            prob_ge = 1.0 - stats.hypergeom.cdf(x - 1, N, S, n) if x > x_min else 1.0
            mean = n * (S / N)
            var = mean * (1 - S / N) * ((N - n) / (N - 1))
            std = math.sqrt(var)

            xs = list(range(x_min, x_max + 1))
            pmf = [round(float(stats.hypergeom.pmf(k, N, S, n)), 6) for k in xs]
            cdf = [round(float(stats.hypergeom.cdf(k, N, S, n)), 6) for k in xs]
            sim = rng.hypergeometric(S, N - S, n, n_sim).tolist()

            steps = [
                f"Diketahui populasi $N={N}$, sukses dalam populasi $S={S}$, sampel $n={n}$, target $x={x}$.",
                f"Rumus Hypergeometrik: $P(X=x) = \\frac{{\\binom{{S}}{{x}} \\binom{{N-S}}{{n-x}}}}{{\\binom{{N}}{{n}}}}$.",
                f"Hitung kombinasi sukses: $\\binom{{{S}}}{{{x}}} = {c1}$.",
                f"Hitung kombinasi gagal: $\\binom{{{N-S}}}{{{n-x}}} = {c2}$.",
                f"Hitung total cara memilih sampel: $\\binom{{{N}}}{{{n}}} = {c_tot}$.",
                f"Hasil akhir: $P(X={x}) = \\frac{{{c1} \\times {c2}}}{{{c_tot}}} = {prob_eq:.6f}$."
            ]

            result = {
                "title": "Distribusi Hypergeometrik",
                "category": "Diskrit",
                "formula_latex": r"P(X=x) = \frac{\binom{S}{x}\binom{N-S}{n-x}}{\binom{N}{n}}",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"P(X = {x})": round(float(prob_eq), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": xs, "primary": pmf, "cdf": cdf, "target_idx": xs.index(x), "type": "bar"},
                "simulation": sim
            }

        elif dist == "poisson":
            lam = max(0.01, safe_float(params.get("lambda", 5.0), 5.0))
            x = max(0, safe_int(params.get("x", 2), 2))

            prob_eq = stats.poisson.pmf(x, lam)
            prob_le = stats.poisson.cdf(x, lam)
            prob_ge = 1.0 - stats.poisson.cdf(x - 1, lam) if x > 0 else 1.0
            mean = lam
            var = lam
            std = math.sqrt(var)

            max_x = max(x + 6, int(lam + 4 * std) + 1, 10)
            xs = list(range(0, max_x + 1))
            pmf = [round(float(stats.poisson.pmf(k, lam)), 6) for k in xs]
            cdf = [round(float(stats.poisson.cdf(k, lam)), 6) for k in xs]
            sim = rng.poisson(lam, n_sim).tolist()

            steps = [
                f"Diketahui rata-rata kedatangan per interval $\\mu = \\lambda = {lam}$ dan target $x = {x}$.",
                f"Rumus Poisson: $P(X=x) = \\frac{{\\lambda^x e^{{-\\lambda}}}}{{x!}}$ dengan $e \\approx 2.71828$.",
                f"Hitung pembilang: ${lam}^{{{x}}} = {lam**x:.6f}$ dan $e^{{-{lam}}} = {math.exp(-lam):.6f}$.",
                f"Hitung penyebut: ${x}! = {math.factorial(x)}$.",
                f"Hasil akhir: $P(X={x}) = \\frac{{{lam**x:.4f} \\times {math.exp(-lam):.6f}}}{{{math.factorial(x)}}} = {prob_eq:.6f}$.",
                f"Sifat khas Poisson: $\\mu = \\sigma^2 = {lam:.4f}$ dan $\\sigma = {std:.4f}$."
            ]

            result = {
                "title": "Distribusi Poisson",
                "category": "Diskrit",
                "formula_latex": r"P(X=x) = \frac{\mu^x e^{-\mu}}{x!}",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"P(X = {x})": round(float(prob_eq), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": xs, "primary": pmf, "cdf": cdf, "target_idx": x, "type": "bar"},
                "simulation": sim
            }

        # ================= KONTINU =================
        elif dist == "uniform":
            a = safe_float(params.get("a", 70), 70)
            b = max(a + 0.01, safe_float(params.get("b", 90), 90))
            x = safe_float(params.get("x", 85), 85)

            density = 1.0 / (b - a)
            prob_le = stats.uniform.cdf(x, loc=a, scale=b - a)
            prob_ge = 1.0 - prob_le
            mean = (a + b) / 2.0
            var = ((b - a) ** 2) / 12.0
            std = math.sqrt(var)

            xs = np.linspace(a - (b - a) * 0.15, b + (b - a) * 0.15, 120)
            pdf = [round(float(stats.uniform.pdf(k, loc=a, scale=b - a)), 6) for k in xs]
            cdf = [round(float(stats.uniform.cdf(k, loc=a, scale=b - a)), 6) for k in xs]
            sim = rng.uniform(a, b, n_sim).tolist()

            steps = [
                f"Diketahui batas bawah $a = {a}$, batas atas $b = {b}$, dan nilai uji $x = {x}$.",
                f"Rumus PDF Uniform: $f(x) = \\frac{{1}}{{b-a}} = \\frac{{1}}{{{b}-{a}}} = {density:.6f}$ untuk $a \\le x \\le b$.",
                f"Hitung probabilitas kumulatif: $P(X \\le {x}) = \\frac{{x-a}}{{b-a}} = \\frac{{{max(0, min(b-a, x-a)):.2f}}}{{{b-a:.2f}}} = {prob_le:.6f}$.",
                f"Hitung komplemen: $P(X \\ge {x}) = 1 - {prob_le:.6f} = {prob_ge:.6f}$.",
                f"Rata-rata: $\\mu = \\frac{{a+b}}{{2}} = {mean:.4f}$, Standar deviasi: $\\sigma = \\sqrt{{\\frac{{(b-a)^2}}{{12}}}} = {std:.4f}$."
            ]

            result = {
                "title": "Distribusi Uniform Kontinu",
                "category": "Kontinu",
                "formula_latex": r"f(x) = \frac{1}{b-a}, \quad a \le x \le b",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"f({x}) [PDF]": round(float(stats.uniform.pdf(x, loc=a, scale=b - a)), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": [round(float(v), 2) for v in xs], "primary": pdf, "cdf": cdf, "target_x": x, "type": "line"},
                "simulation": sim
            }

        elif dist == "normal":
            mu = safe_float(params.get("mu", 4200), 4200)
            sigma = max(0.01, safe_float(params.get("sigma", 225), 225))
            x = safe_float(params.get("x", 4600), 4600)

            z = (x - mu) / sigma
            pdf_val = stats.norm.pdf(x, loc=mu, scale=sigma)
            prob_le = stats.norm.cdf(x, loc=mu, scale=sigma)
            prob_ge = 1.0 - prob_le
            var = sigma ** 2

            xs = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 120)
            pdf = [round(float(stats.norm.pdf(k, loc=mu, scale=sigma)), 8) for k in xs]
            cdf = [round(float(stats.norm.cdf(k, loc=mu, scale=sigma)), 6) for k in xs]
            sim = rng.normal(mu, sigma, n_sim).tolist()

            steps = [
                f"Diketahui rata-rata $\\mu = {mu}$, standar deviasi $\\sigma = {sigma}$, dan nilai observasi $x = {x}$.",
                f"Transformasi ke skor standar $Z$: $Z = \\frac{{x - \\mu}}{{\\sigma}} = \\frac{{{x} - {mu}}}{{{sigma}}} = {z:.4f}$.",
                f"Hitung densitas (PDF): $f({x}) = \\frac{{1}}{{\\sigma\\sqrt{{2\\pi}}}} e^{{-\\frac{{1}}{{2}}Z^2}} = {pdf_val:.6f}$.",
                f"Cari luas area di bawah kurva sebelah kiri: $P(X \\le {x}) = P(Z \\le {z:.4f}) = {prob_le:.6f}$.",
                f"Cari luas area sebelah kanan: $P(X \\ge {x}) = 1 - {prob_le:.6f} = {prob_ge:.6f}$."
            ]

            result = {
                "title": "Distribusi Normal (Gaussian)",
                "category": "Kontinu",
                "formula_latex": r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}",
                "mean": round(mu, 4),
                "variance": round(var, 4),
                "std": round(sigma, 4),
                "probabilities": {
                    "Nilai Z-Score": round(float(z), 4),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": [round(float(v), 2) for v in xs], "primary": pdf, "cdf": cdf, "target_x": x, "type": "line"},
                "simulation": sim
            }

        elif dist == "gamma":
            alpha = max(0.1, safe_float(params.get("alpha", 2.0), 2.0))
            beta = max(0.1, safe_float(params.get("beta", 2.0), 2.0))
            x = max(0.0, safe_float(params.get("x", 3.0), 3.0))

            pdf_val = stats.gamma.pdf(x, a=alpha, scale=beta)
            prob_le = stats.gamma.cdf(x, a=alpha, scale=beta)
            prob_ge = 1.0 - prob_le
            mean = alpha * beta
            var = alpha * (beta ** 2)
            std = math.sqrt(var)

            max_x = max(x * 2, mean + 4 * std, 10)
            xs = np.linspace(0.001, max_x, 120)
            pdf = [round(float(stats.gamma.pdf(k, a=alpha, scale=beta)), 6) for k in xs]
            cdf = [round(float(stats.gamma.cdf(k, a=alpha, scale=beta)), 6) for k in xs]
            sim = rng.gamma(shape=alpha, scale=beta, size=n_sim).tolist()

            steps = [
                f"Diketahui parameter shape $\\alpha = {alpha}$, scale $\\beta = {beta}$, dan titik uji $x = {x}$.",
                f"Rumus PDF Gamma: $f(x) = \\frac{{x^{{\\alpha-1}} e^{{-x/\\beta}}}}{{\\beta^\\alpha \\Gamma(\\alpha)}}$.",
                f"Nilai fungsi Gamma: $\\Gamma({alpha}) = {math.gamma(alpha):.6f}$.",
                f"Hitung nilai densitas di $x={x}$: $f({x}) = {pdf_val:.6f}$.",
                f"Hitung probabilitas kumulatif: $P(X \\le {x}) = {prob_le:.6f}$ dan $P(X \\ge {x}) = {prob_ge:.6f}$.",
                f"Ekspektasi: $\\mu = \\alpha\\beta = {mean:.4f}$, Varians: $\\sigma^2 = \\alpha\\beta^2 = {var:.4f}$."
            ]

            result = {
                "title": "Distribusi Gamma",
                "category": "Kontinu",
                "formula_latex": r"f(x) = \frac{x^{\alpha-1} e^{-x/\beta}}{\beta^\alpha \Gamma(\alpha)}",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"f({x}) [PDF]": round(float(pdf_val), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": [round(float(v), 2) for v in xs], "primary": pdf, "cdf": cdf, "target_x": x, "type": "line"},
                "simulation": sim
            }

        elif dist == "beta":
            alpha = max(0.1, safe_float(params.get("alpha", 2.0), 2.0))
            beta_p = max(0.1, safe_float(params.get("beta", 5.0), 5.0))
            x = max(0.001, min(0.999, safe_float(params.get("x", 0.3), 0.3)))

            pdf_val = stats.beta.pdf(x, a=alpha, b=beta_p)
            prob_le = stats.beta.cdf(x, a=alpha, b=beta_p)
            prob_ge = 1.0 - prob_le
            mean = alpha / (alpha + beta_p)
            var = (alpha * beta_p) / (((alpha + beta_p) ** 2) * (alpha + beta_p + 1))
            std = math.sqrt(var)
            b_func = (math.gamma(alpha) * math.gamma(beta_p)) / math.gamma(alpha + beta_p)

            xs = np.linspace(0.001, 0.999, 120)
            pdf = [round(float(stats.beta.pdf(k, a=alpha, b=beta_p)), 6) for k in xs]
            cdf = [round(float(stats.beta.cdf(k, a=alpha, b=beta_p)), 6) for k in xs]
            sim = rng.beta(a=alpha, b=beta_p, size=n_sim).tolist()

            steps = [
                f"Diketahui parameter Beta $\\alpha = {alpha}$, $\\beta = {beta_p}$, dan nilai uji $x = {x} \\in (0,1)$.",
                f"Rumus PDF Beta: $f(x) = \\frac{{x^{{\\alpha-1}}(1-x)^{{\\beta-1}}}}{{B(\\alpha,\\beta)}}$.",
                f"Hitung konstanta Beta: $B({alpha},{beta_p}) = \\frac{{\\Gamma({alpha})\\Gamma({beta_p})}}{{\\Gamma({alpha+beta_p})}} = {b_func:.6f}$.",
                f"Substitusi ke PDF: $f({x}) = {pdf_val:.6f}$.",
                f"Probabilitas kumulatif: $P(X \\le {x}) = {prob_le:.6f}$, dan $P(X \\ge {x}) = {prob_ge:.6f}$.",
                f"Ekspektasi: $\\mu = \\frac{{\\alpha}}{{\\alpha+\\beta}} = {mean:.4f}$, Varians: $\\sigma^2 = {var:.4f}$."
            ]

            result = {
                "title": "Distribusi Beta",
                "category": "Kontinu",
                "formula_latex": r"f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}",
                "mean": round(mean, 4),
                "variance": round(var, 4),
                "std": round(std, 4),
                "probabilities": {
                    f"f({x}) [PDF]": round(float(pdf_val), 6),
                    f"P(X ≤ {x})": round(float(prob_le), 6),
                    f"P(X ≥ {x})": round(float(prob_ge), 6),
                },
                "steps": steps,
                "chart": {"labels": [round(float(v), 3) for v in xs], "primary": pdf, "cdf": cdf, "target_x": x, "type": "line"},
                "simulation": sim
            }
        else:
            return jsonify({"error": "Distribusi tidak dikenali"}), 400

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ai-analyze", methods=["POST"])
def ai_analyze():
    payload = request.get_json() or {}
    title = payload.get("title", "Distribusi Probabilitas")
    probs = payload.get("probabilities", {})
    mean = payload.get("mean", 0)
    std = payload.get("std", 0)
    params = payload.get("params", {})

    prompt = (
        f"Anda adalah asisten dosen Statistika & Pemodelan. Analisis hasil perhitungan {title} berikut:\n"
        f"- Parameter Input: {params}\n"
        f"- Rata-rata (Mean): {mean}, Standar Deviasi: {std}\n"
        f"- Hasil Probabilitas: {probs}\n\n"
        "Buat output terstruktur dalam Bahasa Indonesia yang rapi:\n"
        "1. **Rangkuman Interpretasi** (makna praktis dari nilai probabilitas dan sebaran data tersebut).\n"
        "2. **Soal Studi Kasus Baru** (1 soal cerita kontekstual di dunia nyata/teknik informatika yang menggunakan angka mendekati parameter di atas, lengkap dengan pertanyaan a, b, c).\n"
        "3. **Kunci Jawaban Singkat** untuk soal studi kasus tersebut."
    )

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        fallback_text = (
            f"**Rangkuman Interpretasi ({title}):**\n"
            f"Distribusi ini memiliki pusat data (rata-rata) di **{mean}** dengan tingkat penyebaran (standar deviasi) sebesar **{std}**. "
            f"Berdasarkan parameter `{params}`, hasil perhitungan probabilitas utama adalah **{probs}**.\n\n"
            f"**Soal Studi Kasus (Mode Lokal — Set `GROQ_API_KEY` untuk AI Dinamis):**\n"
            f"Sebuah sistem layanan kampus memodelkan fenomena operasional harian menggunakan **{title}** dengan parameter mendekati `{params}`. "
            f"Tentukan nilai ekspektasi harian, standar deviasi, dan interpretasikan risiko apabila terjadi nilai ekstrem melebihi titik uji saat ini."
        )
        return jsonify({"analysis": fallback_text, "source": "fallback"})

    try:
        res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7
            },
            timeout=25
        )
        data = res.json()

        if "choices" not in data:
            err_msg = data.get("error", {}).get("message", str(data))
            return jsonify({"analysis": f"Error dari Groq API ({res.status_code}): {err_msg}", "source": "error"}), 500

        text = data["choices"][0]["message"]["content"]
        return jsonify({"analysis": text, "source": "groq"})
    except Exception as e:
        return jsonify({"analysis": f"Gagal memanggil Groq API: {str(e)}", "source": "error"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
