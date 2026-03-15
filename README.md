# Flask ML Driving Simulator

A starter Flask application that simulates a car learning to drive around a race track.

## Features
- Top-down race track with inner grass and outer grass penalties
- One learning car that tries to stay on course and complete laps
- Evolution-style policy search across generations
- Live Flask dashboard
- Best-run ghost trails and recent episode history

## Run

```bash
cd car_rl_flask
python -m venv .venv
source .venv/bin/activate
pip install flask
python app.py
```

Open:
- Local machine: `http://127.0.0.1:5000`
- From another machine on the network: `http://YOUR_PC_IP:5000`

## If running on your SSH PC
Use SSH port forwarding from your Mac:

```bash
ssh -L 5000:localhost:5000 youruser@your-pc-ip
```

Then open on your Mac:

```text
http://localhost:5000
```

## Main files
- `app.py` - simulation, simple agent training loop, Flask routes
- `templates/index.html` - dashboard layout
- `static/app.js` - rendering and polling
- `static/style.css` - styling

## Notes
This is a starter project. The current "learning" is a simple population search with mutated linear policies. Next upgrades could include:
- proper Gym environment
- PPO or DQN agent
- moving opponent cars
- per-lap checkpoint rewards
- saved model checkpoints
- replay controls
