"""
Move360 - Ar-Ge Kavram Kanıtı (Proof of Concept) Prototipi
==========================================================
Bu prototip, Move360 platformunun dört Ar-Ge bileşenini SENTETİK veri üzerinde
çalıştırır ve klasik yaklaşımlarla karşılaştırır:

  1) Süre tahmini (makine öğrenmesi)      -> Gradyan artırma vs. basit ortalama
  2) Stokastik çizelgeleme (Monte Carlo)  -> Tamponlu takvim vs. statik (Gantt) takvim
  3) MILP ile tedarikçi eşleştirme        -> Optimizasyon vs. "en ucuzu seç" kuralı
  4) Bayes itibar puanı                   -> Bayes ortalaması vs. basit yıldız ortalaması

NOT: Veriler gerçek değildir; yöntemlerin çalıştığını göstermek için üretilmiştir.
Gerçek parametreler pilot aşamasında tedarikçi ve kullanıcı verisiyle kalibre edilecektir.

Çalıştırmak için:  pip install numpy pandas scipy scikit-learn
                   python move360_prototype.py
"""

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(42)
SERVICES = ["tadilat", "temizlik", "paketleme", "nakliye", "montaj"]
BASE_HOURS = {"tadilat": 16, "temizlik": 5, "paketleme": 6, "nakliye": 7, "montaj": 4}


# ---------------------------------------------------------------------------
# 1) SÜRE TAHMİNİ - Makine öğrenmesi
# ---------------------------------------------------------------------------
def generate_jobs(n):
    """Geçmiş işleri simüle eder. Gerçek süre; hacim, kat, asansör, mesafe,
    trafik saati ve tedarikçi deneyimine bağlıdır (+ rastgele gürültü)."""
    df = pd.DataFrame({
        "service": rng.choice(SERVICES, n),
        "volume_m3": rng.uniform(10, 60, n),          # eşya hacmi
        "floor": rng.integers(0, 12, n),               # kat
        "elevator": rng.integers(0, 2, n),             # asansör var mı
        "distance_km": rng.uniform(2, 45, n),          # iki ev arası mesafe
        "rush_hour": rng.integers(0, 2, n),            # trafik saati mi
        "supplier_exp": rng.uniform(0, 1, n),          # tedarikçi deneyimi (0-1)
    })
    base = df["service"].map(BASE_HOURS)
    load = df["volume_m3"] / 30
    stairs = np.where(df["elevator"] == 1, 0.02, 0.09) * df["floor"]
    travel = np.where(df["service"] == "nakliye",
                      df["distance_km"] / 25 * (1 + 0.6 * df["rush_hour"]), 0)
    skill = 1.25 - 0.45 * df["supplier_exp"]
    df["hours"] = (base * load * (1 + stairs) * skill + travel) * rng.lognormal(0, 0.15, n)
    return df


def duration_model():
    df = generate_jobs(1500)
    X = pd.get_dummies(df.drop(columns="hours"), columns=["service"])
    y = df["hours"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

    # Klasik yaklaşım: hizmet türünün ortalama süresi
    svc_cols = [c for c in X.columns if c.startswith("service_")]
    tr_svc = X_tr[svc_cols].idxmax(axis=1)
    te_svc = X_te[svc_cols].idxmax(axis=1)
    baseline_pred = te_svc.map(y_tr.groupby(tr_svc).mean())
    mae_base = mean_absolute_error(y_te, baseline_pred)

    # Ar-Ge yaklaşımı: gradyan artırma (orta tahmin + %80'lik üst sınır)
    gb = GradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
    gb_p80 = GradientBoostingRegressor(loss="quantile", alpha=0.8, random_state=0).fit(X_tr, y_tr)
    mae_gb = mean_absolute_error(y_te, gb.predict(X_te))
    coverage = (y_te <= gb_p80.predict(X_te)).mean()

    return {"mae_base": mae_base, "mae_gb": mae_gb,
            "improvement": 1 - mae_gb / mae_base, "p80_coverage": coverage}


# ---------------------------------------------------------------------------
# 2) STOKASTİK ÇİZELGELEME - Monte Carlo
# ---------------------------------------------------------------------------
def schedule_simulation(n_sim=20000):
    """Zincir: tadilat -> temizlik -> paketleme -> nakliye -> montaj.
    Statik takvim her işe ortalama süre kadar yer ayırır (Gantt mantığı).
    Stokastik takvim, süre dağılımının %80'lik değerini kullanarak tampon ekler.
    Bir iş kendi zaman dilimini aşarsa sonraki iş için 'çakışma' sayılır."""
    chain = SERVICES
    sigma = 0.30  # süre belirsizliği (log-normal)
    samples = {s: BASE_HOURS[s] * rng.lognormal(0, sigma, n_sim) for s in chain}

    def evaluate(slot):
        """Her işin planlanan başlangıcı = önceki işlerin ayrılan sürelerinin toplamı.
        Bir iş, önceki iş geciktiği için planlanan saatinde başlayamıyorsa 'kayan randevu' sayılır."""
        planned_start, shifted = 0.0, np.zeros(n_sim)
        actual_end = np.zeros(n_sim)
        for s in chain:
            shifted += actual_end > planned_start + 1e-9       # ekip geldiğinde önceki iş bitmemiş
            actual_start = np.maximum(actual_end, planned_start)
            actual_end = actual_start + samples[s]
            planned_start += slot[s]
        overrun = actual_end > planned_start + 1e-9           # tüm süreç planlanan bitişi aşıyor
        return shifted.mean(), overrun.mean(), planned_start

    static_slot = {s: samples[s].mean() for s in chain}
    buffer_slot = {s: np.quantile(samples[s], 0.80) for s in chain}
    st_shift, st_over, st_total = evaluate(static_slot)
    bf_shift, bf_over, bf_total = evaluate(buffer_slot)
    return {"st_shift": st_shift, "st_over": st_over, "st_total": st_total,
            "bf_shift": bf_shift, "bf_over": bf_over, "bf_total": bf_total}


# ---------------------------------------------------------------------------
# 3) MILP İLE TEDARİKÇİ EŞLEŞTİRME
# ---------------------------------------------------------------------------
def matching():
    n_jobs, n_sup = 20, 8
    job_xy = rng.uniform(0, 40, (n_jobs, 2))
    job_day = rng.integers(0, 3, n_jobs)                       # müşterinin istediği gün
    sup_xy = rng.uniform(0, 40, (n_sup, 2))
    sup_cap = rng.integers(2, 4, n_sup)                        # günlük kapasite
    sup_days = [set(rng.choice(3, rng.integers(2, 4), replace=False)) for _ in range(n_sup)]
    sup_price = rng.uniform(0.8, 1.2, n_sup)                   # göreli fiyat
    sup_rating = rng.uniform(3.0, 5.0, n_sup)                  # itibar puanı

    dist = np.linalg.norm(job_xy[:, None, :] - sup_xy[None, :, :], axis=2)
    feasible = np.array([[job_day[j] in sup_days[s] for s in range(n_sup)] for j in range(n_jobs)])

    # Fayda = itibar yüksek, fiyat düşük, mesafe kısa
    utility = (sup_rating[None, :] / 5) - 0.6 * sup_price[None, :] - dist / 60

    # --- Klasik kural: her iş için en ucuz tedarikçi (kapasite/takvim kontrolü yok)
    greedy = [int(np.argmin(sup_price)) for _ in range(n_jobs)]
    load = {}
    greedy_violations = 0
    for j, s in enumerate(greedy):
        key = (s, job_day[j])
        load[key] = load.get(key, 0) + 1
        if not feasible[j, s] or load[key] > sup_cap[s]:
            greedy_violations += 1

    # --- MILP: kapasite ve gün kısıtlarına uyarak toplam faydayı en yükselt
    # Karar değişkeni x[j,s] = 1 ise iş j, tedarikçi s'ye atanır (ikili değişken)
    nv = n_jobs * n_sup
    idx = lambda j, s: j * n_sup + s
    c = -utility.flatten()                                  # milp en küçükler -> faydayı eksiyle ver
    rows, lb, ub = [], [], []
    for j in range(n_jobs):                                 # her iş tam olarak bir tedarikçiye
        r = np.zeros(nv); r[[idx(j, s) for s in range(n_sup)]] = 1
        rows.append(r); lb.append(1); ub.append(1)
    for s in range(n_sup):                                  # günlük kapasite kısıtı
        for d in range(3):
            r = np.zeros(nv)
            for j in range(n_jobs):
                if job_day[j] == d:
                    r[idx(j, s)] = 1
            rows.append(r); lb.append(0); ub.append(sup_cap[s])
    upper = feasible.flatten().astype(float)                # tedarikçi o gün çalışmıyorsa x = 0
    res = milp(c, constraints=LinearConstraint(np.array(rows), lb, ub),
               integrality=np.ones(nv), bounds=Bounds(0, upper))
    xsol = res.x.reshape(n_jobs, n_sup)
    assign = [int(np.argmax(xsol[j])) for j in range(n_jobs)]

    return {
        "status": "optimal" if res.success else res.message,
        "greedy_violations": greedy_violations, "n_jobs": n_jobs,
        "milp_violations": 0,
        "greedy_avg_rating": float(np.mean([sup_rating[s] for s in greedy])),
        "milp_avg_rating": float(np.mean([sup_rating[s] for s in assign])),
        "greedy_avg_km": float(np.mean([dist[j, s] for j, s in enumerate(greedy)])),
        "milp_avg_km": float(np.mean([dist[j, s] for j, s in enumerate(assign)])),
    }


# ---------------------------------------------------------------------------
# 4) BAYES İTİBAR PUANI
# ---------------------------------------------------------------------------
def bayes_rating(ratings, m, C=10):
    """Puan = (C*m + toplam) / (C + n). Az yorumda platform ortalamasına yakın kalır."""
    return (C * m + sum(ratings)) / (C + len(ratings))


def rating_demo():
    a = [5]                                   # 1 yorum, 5 yıldız (sahte olabilir)
    b = list(rng.choice([4, 5], 200, p=[0.2, 0.8]))   # 200 yorum, ~4.8
    m = 4.2                                   # platform ortalaması
    return {"A_simple": np.mean(a), "B_simple": np.mean(b),
            "A_bayes": bayes_rating(a, m), "B_bayes": bayes_rating(b, m)}


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    d = duration_model()
    s = schedule_simulation()
    mt = matching()
    r = rating_demo()

    print("=" * 64)
    print("MOVE360 AR-GE PROTOTİPİ - SONUÇLAR (sentetik veri)")
    print("=" * 64)
    print("\n1) Süre tahmini (1.500 simüle iş, %25 test)")
    print(f"   Ortalama mutlak hata - basit ortalama : {d['mae_base']:.2f} saat")
    print(f"   Ortalama mutlak hata - gradyan artırma: {d['mae_gb']:.2f} saat")
    print(f"   İyileşme                              : %{d['improvement']*100:.0f}")
    print(f"   %80 üst sınır tahmininin kapsama oranı: %{d['p80_coverage']*100:.0f}")

    print("\n2) Stokastik çizelgeleme (20.000 Monte Carlo senaryosu, 5 ardışık hizmet)")
    print(f"   Statik takvim (ortalama süre, Gantt) -> taşınma başına kayan randevu: {s['st_shift']:.2f}/4,"
          f" planlanan bitişi aşma olasılığı %{s['st_over']*100:.0f} (plan {s['st_total']:.0f} saat)")
    print(f"   Stokastik takvim (%80 tampon)        -> taşınma başına kayan randevu: {s['bf_shift']:.2f}/4,"
          f" planlanan bitişi aşma olasılığı %{s['bf_over']*100:.0f} (plan {s['bf_total']:.0f} saat)")

    print(f"\n3) Tedarikçi eşleştirme ({mt['n_jobs']} iş, 8 tedarikçi, 3 gün) - çözüm: {mt['status']}")
    print(f"   'En ucuzu seç' kuralı -> kapasite/takvim ihlali: {mt['greedy_violations']}/{mt['n_jobs']} iş,"
          f" ort. itibar {mt['greedy_avg_rating']:.2f}, ort. mesafe {mt['greedy_avg_km']:.1f} km")
    print(f"   MILP optimizasyonu    -> kapasite/takvim ihlali: 0/{mt['n_jobs']} iş,"
          f" ort. itibar {mt['milp_avg_rating']:.2f}, ort. mesafe {mt['milp_avg_km']:.1f} km")

    print("\n4) İtibar puanı (platform ortalaması 4,2)")
    print(f"   Tedarikçi A (1 yorum)  : basit {r['A_simple']:.2f}  | Bayes {r['A_bayes']:.2f}")
    print(f"   Tedarikçi B (200 yorum): basit {r['B_simple']:.2f}  | Bayes {r['B_bayes']:.2f}")
    print("   -> Basit ortalamada A öne geçer; Bayes puanında güvenilir olan B öne geçer.")
