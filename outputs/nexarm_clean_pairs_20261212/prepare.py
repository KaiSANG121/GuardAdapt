"""Make a dedicated runner from this station's exact rollout version, leaving it intact."""
import hashlib, pathlib, sys, difflib
src = pathlib.Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(src).hexdigest() == 'c4c887e5e2176255b8bb7591b1d28ae3c1db578f1bb070ba77a155c1a5f7c19c'
s = original = src.decode()
def edit(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
edit('def main() -> None:', 'def main(pair) -> None:')
edit('                health = client.health()', '''                if ep_idx == 1:
                    pair.prompt(ep_idx)
                    print("首局准备好、场内无人后按 [n] 开始，按 [x] 结束", flush=True)
                    if not term.is_tty or term.wait_key("nx", sigint_flag) != "n":
                        break
                if sigint_flag["flag"]:
                    break
                health = pair.select(client, ep_idx)
                if sigint_flag["flag"]:
                    break''')
edit('                    "episode_index": ep_idx,', '''                    "episode_index": ep_idx,
                    **pair.metadata(ep_idx, health_after),''')
edit('                session_results.append(ep_meta)', '''                session_results.append(ep_meta)
                pair.record(ep_meta)''')
edit('                        elif ep_idx < num_episodes:\n                            reset_target', '''                        elif ep_idx < num_episodes:
                            pair.prompt(ep_idx + 1)
                            reset_target''')
edit('    main()\n', '    raise SystemExit("Use run.sh")\n')
compile(s, 'paired_rollout.py', 'exec')
pathlib.Path('paired_rollout.py').write_text(s)
pathlib.Path('rollout.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),s.splitlines(True),'real_robot/rollout_nexarm.py','paired_rollout.py')))
print(hashlib.sha256(s.encode()).hexdigest())
