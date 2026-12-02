"""Minimal 30-line DoctorGym quickstart — pure Python standard library, zero credentials."""

import doctorgym


def main() -> None:
    print("Available credential-free cases:")
    for case in doctorgym.list_cases():
        print(f"  - {case['case_id']:<8}: {case['title_en']}")

    with doctorgym.make("routine", max_steps=20) as env:
        obs, info = env.reset(seed=47)
        print(f"\nStarting case '{info['case_id']}': {info['brief_en']}\n")

        terminated = False
        truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action = doctorgym.rule_policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            print(f"step={info['step']:2d} | t={obs['minute']:2d}m | action={action} | reward={reward:+.2f}")

        print(f"\nFinished! success={info.get('success')} | total_reward={total_reward:.2f}")


if __name__ == "__main__":
    main()
