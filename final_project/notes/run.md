# Run Commands

## How to start your virtual environment

```
.\.venv\Scripts\Activate.ps1
```

## Running the Python 

## Training Agents

```bash
python .\mlp_dqn_agent.py --days 500 --seed 0 --save .\models\dqn_mlp_2.pt
python .\cnn_dqn_agent.py --days 500 --seed 0 --save .\models\dqn_cnn_2.pt
python .\mlp_ppo_agent.py --days 500 --seed 0 --save .\models\ppo_mlp_2.pt
python .\cnn_ppo_agent.py --days 500 --seed 0 --save .\models\ppo_cnn_2.pt
```

### Farm GUI

```bash
python farm_gui.py --agent mlp-ppo --checkpoint models/mlp_ppo_farm_new.pt
```

```bash
python farm_gui.py --agent mlp-dqn --checkpoint models/dqn_mlp_farm.pt
```

Agent options:
1. `mlp-dqn`
2. `mlp-ppo`
3. `cnn-dqn`
4. `cnn-ppo`