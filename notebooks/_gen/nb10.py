from nblib import md, py, rs, main

cells = [
    md("""## 1. Planning with a known model: value and policy iteration
A 5×5 grid world: start top-left, goal bottom-right (+1), pits (−1), −0.01 per step."""),
    rs(r'''
use dsml::rl::env::GridWorld;
use dsml::rl::dp::{value_iteration, policy_iteration};

let env = GridWorld::new(5, 5, vec![6, 8, 12, 17]);
let (v, pi) = value_iteration(&env, 0.95, 1e-6, 1000);
let (v2, pi2) = policy_iteration(&env, 0.95, 100);
let arrows = ['^', '>', 'v', '<'];
for r in 0..5 {
    let row: String = (0..5).map(|c| { let s = r * 5 + c;
        if env.is_terminal(s) { if s == env.goal() { 'G' } else { 'X' } } else { arrows[pi[s]] } }).collect();
    println!("{row}   values: {:?}", (0..5).map(|c| (v[r * 5 + c] * 100.0).round() / 100.0).collect::<Vec<_>>());
}
println!("policy iteration agrees with value iteration: {}", pi == pi2 && v.iter().zip(&v2).all(|(a, b)| (a - b).abs() < 1e-3));
nb::emit("v", &v);
'''),
    py(r'''
plt.figure(figsize=(3.5, 3.2)); plt.imshow(np.array(rs["v"]).reshape(5, 5), cmap="viridis"); plt.colorbar()
plt.title("state values"); plt.xticks([]); plt.yticks([]); plt.show()
'''),
    md("## 2. Learning from experience: Q-learning, SARSA, Dyna-Q and bandits"),
    rs(r'''
use dsml::rl::env::{GridWorld, Bandit};
use dsml::rl::tabular::{train_td, TdAlgo, TdConfig, greedy_policy};
use dsml::rl::model_based::{dyna_q, DynaConfig};
use dsml::rl::bandit::{run_bandit, Strategy};

let mut env = GridWorld::new(5, 5, vec![6, 8, 12, 17]);
let (qq, ret_q) = train_td(&mut env, TdAlgo::QLearning, &TdConfig::default(), 0);
let (_, ret_s) = train_td(&mut env, TdAlgo::Sarsa, &TdConfig::default(), 0);
let (_, ret_d) = dyna_q(&mut env, &DynaConfig::default(), 0);
let (_, opt) = dsml::rl::dp::value_iteration(&env, 0.95, 1e-6, 1000);
let learned = greedy_policy(&qq);
let agree = (0..25).filter(|&s| !env.is_terminal(s) && learned[s] == opt[s]).count();
println!("Q-learning greedy policy matches the optimal one in {agree} of {} states", (0..25).filter(|&s| !env.is_terminal(s)).count());
println!("Dyna-Q (20 planning steps per real step) reaches a positive return after {} episodes",
         ret_d.iter().position(|&r| r > 0.0).unwrap_or(ret_d.len()));
nb::emit("ret_q", &ret_q);
nb::emit("ret_s", &ret_s);

let b = Bandit { probs: vec![0.2, 0.5, 0.55, 0.7] };
for (name, s) in [("epsilon-greedy 0.1", Strategy::EpsilonGreedy(0.1)), ("UCB1", Strategy::Ucb1), ("Thompson", Strategy::Thompson)] {
    let regret = run_bandit(&b, s, 2000, 0);
    println!("bandit {name:<20} cumulative regret after 2000 pulls: {:.1}", regret.last().unwrap());
    nb::emit(&format!("regret_{name}"), &regret);
}
'''),
    py(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
smooth = lambda r: np.convolve(r, np.ones(20) / 20, mode="valid")
ax[0].plot(smooth(rs["ret_q"]), label="Q-learning"); ax[0].plot(smooth(rs["ret_s"]), label="SARSA")
ax[0].set_xlabel("episode"); ax[0].set_ylabel("return (20-episode mean)"); ax[0].legend()
for k in [k for k in rs if k.startswith("regret_")]:
    ax[1].plot(rs[k], label=k[7:])
ax[1].set_xlabel("pull"); ax[1].set_ylabel("cumulative regret"); ax[1].legend(); plt.tight_layout(); plt.show()
'''),
    md("""## 3. Deep RL on CartPole: DQN and PPO
Greedy-policy scores are averaged over 10 episodes (an episode lasts at most 200 steps, so 200 is the best score)."""),
    rs(r'''
use dsml::core::Rng;
use dsml::rl::env::{CartPole, rollout};
use dsml::rl::dqn::{Dqn, DqnConfig};
use dsml::rl::actor_critic::{Ppo, Collector};

let mut rng = Rng::new(3);
let score = |f: &dyn Fn(&[f32]) -> usize, rng: &mut Rng| {
    let mut e = CartPole::default();
    (0..10).map(|_| rollout(&mut e, |o| f(o), rng)).sum::<f32>() / 10.0
};

let t = std::time::Instant::now();
let mut ppo = Ppo::new(4, 2, 64, 3e-3, 7);
let before = score(&|o| ppo.net.act_greedy(o), &mut rng);
let mut col = Collector::new(CartPole::default(), &mut rng);
let ep_returns = ppo.learn(&mut col, 25_000, &mut rng);
let after = score(&|o| ppo.net.act_greedy(o), &mut rng);
println!("PPO: greedy score {before:.0} -> {after:.0} after 25k steps ({:.1}s)", t.elapsed().as_secs_f32());
nb::emit("ppo", &ep_returns);

let t = std::time::Instant::now();
let mut dqn = Dqn::new(4, 2, DqnConfig::default(), 0);
let mut env = CartPole::default();
let dqn_returns: Vec<f32> = (0..150).map(|_| dqn.train_episode(&mut env, &mut rng)).collect();
println!("DQN: greedy score after 150 episodes {:.0} ({:.1}s)", score(&|o| dqn.act_greedy(o), &mut rng), t.elapsed().as_secs_f32());
nb::emit("dqn", &dqn_returns);
'''),
    py(r'''
plt.plot(rs["ppo"], label="PPO (training episodes)"); plt.plot(rs["dqn"], label="DQN (training episodes)", alpha=0.7)
plt.xlabel("episode"); plt.ylabel("return"); plt.legend(); plt.show()
'''),
    md("""## 4. Continuous control: SAC and model-based RL
A point mass must move to the origin (actions in [−1, 1]). SAC learns a policy from experience;
model-based RL fits a dynamics model and plans with the cross-entropy method (CEM) through it."""),
    rs(r'''
use dsml::core::Rng;
use dsml::rl::continuous::{PointMass, Sac, SacConfig, rollout_continuous, ContinuousEnv};
use dsml::rl::model_based::{mbrl, MbrlConfig, CemPlanner, PolyDynamics};

let mut rng = Rng::new(0);
let mut agent = Sac::new(1, 1, SacConfig { warmup: 300, ..SacConfig::default() }, 1);
let eval = |agent: &Sac, rng: &mut Rng| { let mut e = PointMass::default();
    (0..20).map(|_| rollout_continuous(&mut e, |o| agent.act_deterministic(o), rng)).sum::<f32>() / 20.0 };
let before = eval(&agent, &mut rng);
let t = std::time::Instant::now();
agent.learn(&mut PointMass::default(), 3_000, &mut rng);
println!("SAC: mean return {before:.2} -> {:.2} after 3k steps ({:.1}s); entropy weight alpha = {:.3}",
         eval(&agent, &mut rng), t.elapsed().as_secs_f32(), agent.alpha());

let mut env = PointMass::default();
let mut model = PolyDynamics::new(1e-4);
let reward = |_: &[f32], _: &[f32], n: &[f32]| -n[0].abs();
let mut planner = CemPlanner::default();
planner.horizon = 8;
planner.population = 100;
let cfg = MbrlConfig { random_episodes: 8, mpc_episodes: 6, explore_std: 0.0, planner };
let (returns, data) = mbrl(&mut env, &mut model, &cfg, Some(&reward), 3);
println!("model-based RL: {} transitions collected, one-step model MSE {:.2e}", data.len(), model.obs_mse(&data));
println!("MPC episode returns: {:?}  (random actions score about -12, heading straight to 0 about -1.5)",
         returns.iter().map(|r| (r * 100.0).round() / 100.0).collect::<Vec<_>>());
'''),
    md("""## 5. Environments over HTTP (Gymnasium-style)
`dsml gym-serve` exposes DSML's environments through the gym-http-api protocol, and `dsml_gym.RemoteEnv`
is a Gymnasium-style client. Here Python plays CartPole through the Rust server with a simple
hand-written controller. The server needs a bearer token unless it is bound to localhost only."""),
    py(r'''
import os, sys, subprocess
ROOT = os.path.abspath("..")
sys.path.insert(0, os.path.join(ROOT, "python"))
from dsml_gym import RemoteEnv, serve_local
exe = os.path.join(ROOT, "target", "release", "dsml.exe" if sys.platform == "win32" else "dsml")
if not os.path.exists(exe):
    subprocess.run(["cargo", "build", "--release", "-p", "dsml", "--bin", "dsml"], cwd=ROOT, check=True)

with serve_local(exe) as url:
    env = RemoteEnv(url, "CartPole-v1")
    print("server:", url, "| action space:", env.action_space, "| observation space:", env.observation_space)
    totals = {}
    for name, policy in [("random", lambda o: env.action_space.sample()),
                         ("pole-angle controller", lambda o: int(o[2] + 0.5 * o[3] > 0))]:
        scores = []
        for ep in range(5):
            obs, info = env.reset(seed=ep)
            total, done = 0.0, False
            while not done:
                obs, r, terminated, truncated, info = env.step(policy(obs))
                total += r; done = terminated or truncated
            scores.append(total)
        print(f"{name:<22} returns {scores}")
    env.close()
'''),
]

main("10_reinforcement_learning", "Reinforcement learning",
     """`dsml::rl`: dynamic programming, tabular TD learning, Dyna-Q, bandits, DQN, REINFORCE, A2C and PPO,
SAC for continuous actions, model-based RL with a learned dynamics model and CEM planning, and an
HTTP environment server with a Python Gymnasium-style client.""", cells)
