
# Supply Chain & Logistics Dashboard (Dash)

Dashboard untuk memonitor:
- Inventory (stockout risk, fill rate)
- Shipping performance (on-time vs lead time)
- Supplier performance (scorecard)
- Transportation cost (mode/route) + bottleneck list
- Advanced analytics (regression driver cost, clustering supplier, ARIMA forecast)

## 1) Jalankan lokal
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Lalu buka browser: http://127.0.0.1:8050

## 2) Struktur folder
```
.
├─ app.py
├─ data/
│  └─ supply_chain_data.csv
└─ assets/
   └─ style.css
```

## 3) Deploy gampang via GitHub → Render (recommended)
Karena Dash adalah web app server, GitHub Pages tidak bisa menjalankan Python server.
Cara yang paling “GitHub-friendly” adalah Render: connect repo GitHub → auto build & deploy.

- Push repo ini ke GitHub
- Buat Render Web Service (Python)
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:server`

(Alternatif) Heroku/Railway/DigitalOcean App Platform juga mirip.

## Catatan penting data
Dataset tidak punya kolom tanggal asli. Aplikasi membuat timeline sintetis dari urutan SKU untuk demo ARIMA.
Di perusahaan, gantikan dengan `order_date / ship_date` dari ERP/WMS/TMS.
