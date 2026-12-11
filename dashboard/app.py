"""
dashboard/app.py
-----------------
A lightweight Flask dashboard that visualizes the real-time loan risk
monitor (amounts in INR/Rs).

Run:  python dashboard/app.py
Then open http://127.0.0.1:5000 in a browser.
"""

import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string

sys.path.append(str(Path(__file__).resolve().parent.parent))
from engine.risk_engine import RiskEngine  # noqa: E402
from engine.stream_monitor import ApplicationStream, RealTimeMonitor  # noqa: E402

app = Flask(__name__)

engine = RiskEngine()
monitor = RealTimeMonitor(engine, window=300)
stream = ApplicationStream()

STREAM_INTERVAL_SECONDS = 1.5


def background_stream():
    for applicant in stream.stream(n=None, interval=STREAM_INTERVAL_SECONDS):
        monitor.process(applicant, verbose=False)


@app.route("/api/stats")
def api_stats():
    return jsonify(monitor.stats.summary())


@app.route("/api/recent")
def api_recent():
    n = 15
    recent = list(monitor.stats.records)[-n:][::-1]
    return jsonify(recent)


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Real-Time Loan Risk Monitor</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0b0f19; --card: #131a2a; --border: #232c42;
    --text: #e5e9f0; --muted: #8b93a7;
    --green: #3ddc97; --red: #ff5c72; --amber: #ffb84d; --blue: #5b8cff;
  }
  * { box-sizing: border-box; }
  body {
    background: var(--bg); color: var(--text);
    font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; padding: 24px;
  }
  h1 { font-size: 20px; margin: 0 0 4px 0; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 24px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 24px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }
  .card .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .card .value { font-size: 26px; font-weight: 700; margin-top: 6px; }
  .green { color: var(--green); } .red { color: var(--red); } .amber { color: var(--amber); } .blue { color: var(--blue); }
  .panels { display: grid; grid-template-columns: 1.1fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .panels { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }
  .panel h2 { font-size: 14px; margin: 0 0 12px 0; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  .badge { padding: 2px 8px; border-radius: 20px; font-size: 11px; font-weight: 600; }
  .b-approved { background: rgba(61,220,151,.15); color: var(--green); }
  .b-rejected { background: rgba(255,92,114,.15); color: var(--red); }
  .b-review { background: rgba(255,184,77,.15); color: var(--amber); }
  canvas { max-height: 260px; }
  .live-dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--green); margin-right:6px; animation: pulse 1.5s infinite; }
  @keyframes pulse { 0%{opacity:1} 50%{opacity:.3} 100%{opacity:1} }
</style>
</head>
<body>
  <h1><span class="live-dot"></span>Real-Time Loan Risk Monitor</h1>
  <div class="sub">Live scoring of incoming loan applications (amounts in Rs) &middot; auto-refreshes every 2s</div>

  <div class="grid">
    <div class="card"><div class="label">Applications Seen</div><div class="value blue" id="s-total">--</div></div>
    <div class="card"><div class="label">Approval Rate</div><div class="value green" id="s-approval">--</div></div>
    <div class="card"><div class="label">Rejection Rate</div><div class="value red" id="s-rejection">--</div></div>
    <div class="card"><div class="label">Manual Review</div><div class="value amber" id="s-review">--</div></div>
    <div class="card"><div class="label">Avg Risk (recent)</div><div class="value" id="s-avgrisk">--</div></div>
    <div class="card"><div class="label">Approved Volume</div><div class="value green" id="s-volume">--</div></div>
  </div>

  <div class="panels">
    <div class="panel">
      <h2>Live Applications</h2>
      <table>
        <thead><tr><th>ID</th><th>Risk</th><th>Category</th><th>Decision</th><th>Approved (Rs)</th></tr></thead>
        <tbody id="recent-body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Decision Mix</h2>
      <canvas id="pieChart"></canvas>
    </div>
  </div>

<script>
let pieChart;
function badge(cls, text) { return `<span class="badge ${cls}">${text}</span>`; }

async function refresh() {
  const stats = await (await fetch('/api/stats')).json();
  if (stats.total_seen) {
    document.getElementById('s-total').textContent = stats.total_seen;
    document.getElementById('s-approval').textContent = (stats.approval_rate*100).toFixed(0) + '%';
    document.getElementById('s-rejection').textContent = (stats.rejection_rate*100).toFixed(0) + '%';
    document.getElementById('s-review').textContent = (stats.review_rate*100).toFixed(0) + '%';
    document.getElementById('s-avgrisk').textContent = (stats.avg_risk_recent*100).toFixed(1) + '%';
    document.getElementById('s-volume').textContent = 'Rs ' + stats.total_approved_volume.toLocaleString(undefined,{maximumFractionDigits:0});

    const data = [stats.approval_rate, stats.rejection_rate, stats.review_rate];
    if (!pieChart) {
      pieChart = new Chart(document.getElementById('pieChart'), {
        type: 'doughnut',
        data: { labels: ['Approved', 'Rejected', 'Manual Review'],
          datasets: [{ data: data, backgroundColor: ['#3ddc97', '#ff5c72', '#ffb84d'], borderWidth: 0 }] },
        options: { plugins: { legend: { labels: { color: '#e5e9f0' } } } }
      });
    } else {
      pieChart.data.datasets[0].data = data;
      pieChart.update();
    }
  }

  const recent = await (await fetch('/api/recent')).json();
  const body = document.getElementById('recent-body');
  body.innerHTML = recent.map(r => {
    let cls = r.eligibility === 'APPROVED' ? 'b-approved' : (r.eligibility === 'REJECTED' ? 'b-rejected' : 'b-review');
    return `<tr>
      <td>${r.applicant_id}</td>
      <td>${(r.risk_probability*100).toFixed(1)}%</td>
      <td>${r.risk_category}</td>
      <td>${badge(cls, r.eligibility)}</td>
      <td>Rs ${r.approved_amount.toLocaleString(undefined,{maximumFractionDigits:0})}</td>
    </tr>`;
  }).join('');
}

refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


def start_background_stream():
    t = threading.Thread(target=background_stream, daemon=True)
    t.start()


if __name__ == "__main__":
    start_background_stream()
    time.sleep(1)
    app.run(host="127.0.0.1", port=5000, debug=False)