const canvas = document.getElementById('simCanvas');
const ctx = canvas.getContext('2d');
const metricsEl = document.getElementById('metrics');
const sensorsEl = document.getElementById('sensors');
const historyEl = document.getElementById('history');
const bestRunsEl = document.getElementById('bestRuns');
const pauseBtn = document.getElementById('pauseBtn');
const resumeBtn = document.getElementById('resumeBtn');

let paused = false;
let latestState = null;

function drawBackground() {
  ctx.fillStyle = '#7eb26d';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function pathFromPoints(points) {
  if (!points || points.length === 0) return;
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y);
  }
  ctx.closePath();
}

function drawTrack(track) {
  drawBackground();

  // Outer asphalt
  ctx.fillStyle = '#5f646c';
  pathFromPoints(track.outer);
  ctx.fill();

  // Inner grass hole
  ctx.fillStyle = '#7eb26d';
  pathFromPoints(track.inner);
  ctx.fill();

  // Lane divider using center line
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.7)';
  ctx.lineWidth = 3;
  ctx.setLineDash([16, 14]);
  ctx.beginPath();
  ctx.moveTo(track.center[0].x, track.center[0].y);
  for (let i = 1; i < track.center.length; i++) ctx.lineTo(track.center[i].x, track.center[i].y);
  ctx.stroke();
  ctx.restore();

  // Start / finish line
  const p = track.center[0];
  ctx.save();
  ctx.translate(p.x, p.y);
  ctx.rotate(Math.PI / 2);
  for (let i = -3; i < 3; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#ffffff' : '#202020';
    ctx.fillRect(i * 8, -46, 8, 18);
  }
  ctx.restore();
}

function drawTrail(points, color, width, alpha = 1, dashed = false) {
  if (!points || points.length < 2) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([7, 7]);
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  ctx.stroke();
  ctx.restore();
}

function drawCar(car) {
  ctx.save();
  ctx.translate(car.x, car.y);
  ctx.rotate(car.heading);

  ctx.fillStyle = '#3ddc57';
  ctx.fillRect(-18, -10, 36, 20);
  ctx.fillStyle = '#1f2937';
  ctx.fillRect(-8, -7, 16, 14);
  ctx.fillStyle = '#0b0f18';
  ctx.fillRect(-14, -12, 8, 4);
  ctx.fillRect(6, -12, 8, 4);
  ctx.fillRect(-14, 8, 8, 4);
  ctx.fillRect(6, 8, 8, 4);

  ctx.restore();
}

function drawSensors(car, sensors) {
  if (!sensors) return;
  const angles = [-0.95, -0.45, 0.0, 0.45, 0.95];
  ctx.save();
  ctx.strokeStyle = 'rgba(255, 90, 90, 0.7)';
  ctx.lineWidth = 2;
  angles.forEach((a, i) => {
    const ang = car.heading + a;
    const d = sensors[i] || 0;
    ctx.beginPath();
    ctx.moveTo(car.x, car.y);
    ctx.lineTo(car.x + Math.cos(ang) * d, car.y + Math.sin(ang) * d);
    ctx.stroke();
  });
  ctx.restore();
}

function render(state) {
  latestState = state;
  drawTrack(state.track);

  // Faded best trails
  (state.best_runs || []).forEach((run, idx) => {
    const alpha = 0.18 + idx * 0.08;
    drawTrail(run.trail, '#ffd166', 3, alpha, true);
  });

  // Current trail
  drawTrail(state.car.trail, '#ff4d4d', 4, 1, false);
  drawSensors(state.car, state.sensors);
  drawCar(state.car);
  updateSidePanel(state);
}

function metricItem(label, value, cls = '') {
  return `
    <div class="metric-item ${cls}">
      <div class="label">${label}</div>
      <div class="value">${value}</div>
    </div>`;
}

function updateSidePanel(state) {
  const m = state.metrics;
  metricsEl.innerHTML = [
    metricItem('Generation', m.generation),
    metricItem('Episode', m.episode),
    metricItem('Agent', `${m.agent_index} / ${m.population_size}`),
    metricItem('Reward', m.episode_reward),
    metricItem('Best reward', m.best_reward ?? '—', 'good'),
    metricItem('Speed', state.car.speed),
    metricItem('Laps', state.car.laps),
    metricItem('Progress', `${Math.round(state.car.progress * 100)}%`),
  ].join('');

  const names = ['Front-left wide', 'Front-left', 'Front', 'Front-right', 'Front-right wide'];
  sensorsEl.innerHTML = names.map((name, i) => `
    <div class="sensor-row">
      <span>${name}</span>
      <strong>${state.sensors[i]}</strong>
    </div>`).join('');

  historyEl.innerHTML = (state.history || []).map(item => `
    <div class="history-row">
      <div>
        <div><strong>G${item.generation} · E${item.episode}</strong></div>
        <div class="small">laps ${item.laps}</div>
      </div>
      <div class="warn">${item.reward}</div>
    </div>`).join('') || '<div class="small">Waiting for episodes…</div>';

  bestRunsEl.innerHTML = (state.best_runs || []).map(item => `
    <div class="history-row">
      <div>
        <div><strong>G${item.generation} · E${item.episode}</strong></div>
        <div class="small">laps ${item.laps}</div>
      </div>
      <div class="good">${item.reward}</div>
    </div>`).join('') || '<div class="small">No best runs yet.</div>';
}

async function poll() {
  if (!paused) {
    try {
      const res = await fetch('/api/state');
      const data = await res.json();
      render(data);
    } catch (err) {
      console.error(err);
    }
  }
}

pauseBtn.addEventListener('click', () => {
  paused = true;
});

resumeBtn.addEventListener('click', () => {
  paused = false;
  if (latestState) render(latestState);
});

poll();
setInterval(poll, 220);
