#!/usr/bin/env python3
"""Run the paper's rounds of one scenario with the authors' nodes, step by step, and record every message.

Replaces trigger.py (Enter key) and restart_simu_*.sh: the prediction node stays alive over all the rounds, so that
AToM keeps what it learned, while robot, human and mpc are restarted for each round. A step is complete when the new
human position, the robot position and (for the game solver) the updated parameters have been published.
"""
import argparse
import importlib.util
import json
import os
import signal
import subprocess
import tempfile
import time

import numpy as np
import rosgraph
import rospy
import yaml
from helpers.msg import (Point4D, Point4DArray, Point4DThreeArray, Point4DTwoArray, SolverParams,
                         SolverParams3Agent)

SRC = '/catkin_ws/src'
SCEN = {
    1: dict(pkg='simu_1', cfg='1_2AgentExchange_config.yaml', solver='simple_2_agent_exchange',
            nodes=dict(robot='robot.py', human='human.py', mpc='mpc.py'),
            base=dict(cv='baseline_cv.py', sf='baseline_sf.py', trajectron='baseline_trajectron.py',
                      memonet='baseline_memonet.py'),
            keys=('human_v', 'human_detour'), agent=2, max_steps=24,
            rounds=[(.8, 4.), (.8, 3.4), (.9, 2.8), (.9, 2.2), (1., 1.6), (1., 1.), (1.1, 1.), (1.1, 1.)]),
    2: dict(pkg='simu_2', cfg='2_3AgentOvertake_config.yaml', solver='corridor_3_agent',
            nodes=dict(robot='robot_3_agent.py', human='human_3_agent_corridor.py', mpc='mpc_3_agent_corridor.py'),
            base=dict(cv='baseline_cv_3_agent.py', sf='baseline_sf_3_agent.py',
                      trajectron='baseline_trajectron_3_agent.py', memonet='baseline_memonet_3_agent.py'),
            keys=('vel_1', 'detour_1', 'vel_2', 'detour_2'), agent=3, max_steps=8,
            rounds=[(.5, 2.5, .7, 0.), (.6, 2.3, .65, .2), (.7, 2.1, .6, .4), (.8, 1.9, .55, .6),
                    (.9, 1.7, .5, .4), (1., 1.5, .45, .2), (1.1, 1.3, .4, 0.), (1.2, 1.1, .35, 0.)]),
    3: dict(pkg='simu_3', cfg='3_2AgentDoorway_config.yaml', solver='2_agent_narrow_door',
            nodes=dict(robot='robot_narrow_door.py', human='human_narrow_door.py', mpc='mpc_narrow_door.py'),
            base=dict(sf='baseline_sf_narrow.py'),
            keys=('human_v', 'human_detour'), agent=2, max_steps=25,
            rounds=[(.5, -2.), (.5, -2.1), (.5, -2.2), (.5, -2.3), (.5, -2.4),
                    (.6, -2.4), (.7, -2.1), (.6, -2.5), (.5, -2.3), (.6, -2.6),
                    (.6, -2.8), (.7, -2.9), (.7, -3.), (.8, -3.1), (.8, -3.2)]),
}


def pts(arr):
    return [[p.x, p.y, p.vx, p.vy] for p in arr.points]


class Recorder:
    def __init__(self, scenario):
        self.n = dict(human=0, robot=0, pred=0, params=0, plan=0)
        self.last = {}
        human = Point4DTwoArray if scenario == 2 else Point4DArray
        results = Point4DThreeArray if scenario == 2 else Point4DTwoArray
        params = SolverParams3Agent if scenario == 2 else SolverParams
        self.subs = [
            rospy.Subscriber('/observed_human', human, self.cb, 'human'),
            rospy.Subscriber('/current_robot', Point4D, self.cb, 'robot'),
            rospy.Subscriber('/predicted_human', Point4DArray, self.cb, 'pred'),
            rospy.Subscriber('/robot_plan', Point4DArray, self.cb, 'plan'),
            rospy.Subscriber('/game_results', results, self.cb, 'game'),
            rospy.Subscriber('/solver_params', params, self.cb, 'params')]

    def cb(self, msg, key):
        self.last[key] = msg
        self.n[key] = self.n.get(key, 0) + 1

    def wait(self, before, keys, limit):
        end = time.time() + limit
        while time.time() < end:
            if all(self.n.get(k, 0) > before.get(k, 0) for k in keys):
                return True
            time.sleep(0.01)
        return False


def start(cmd, log, env=None):
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def connected(names, limit=30):
    """Wait until robot, human, mpc and prediction are registered on the topics of the loop."""
    master = rosgraph.Master('/run_rounds')
    end = time.time() + limit
    while time.time() < end:
        pubs, subs, _ = master.getSystemState()
        pubs, subs = dict(pubs), dict(subs)
        if ('/mpc' in pubs.get('/robot_plan', []) and '/robot' in subs.get('/robot_plan', [])
                and '/human' in pubs.get('/observed_human', []) and '/robot' in pubs.get('/current_robot', [])
                and any('/mpc' in subs.get(t, []) for t in ('/predicted_human', '/game_results'))
                and names in str(subs.get('/observed_human', []))):
            return True
        time.sleep(0.1)
    return False


def human_path(cfg):
    spec = importlib.util.spec_from_file_location('human_door', SRC + '/simu_3/scripts/human_narrow_door.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_trajectory(cfg['x1_start'], cfg['y1_start'], cfg['x1_goal'], cfg['y1_goal'],
                                   cfg['human_detour'], cfg['human_v'])


def may_move(rule, rnd, path, moved, human_x, robot_x):
    """Doorway scenario: does the human walk in this step? (/moving is set by hand by the authors)"""
    if rule == 'never' or rnd >= 10:
        return True
    at_door = human_x <= 1.5 < path[min(moved + 1, len(path) - 1)][0]
    if not at_door or robot_x >= 3.0:
        return True
    return rnd >= 5 and robot_x < human_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', type=int, required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--rep', type=int, default=1)
    ap.add_argument('--sigma-side', default=os.environ.get('SIGMA_SIDE', ''),
                    help='diagnostic: run a temporary copy of mpc.py with this side width of the social zone')
    ap.add_argument('--wait', default='stage', choices=['stage', 'never'])
    args = ap.parse_args()
    sc = SCEN[args.scenario]
    game = args.method in ('atom', 'frozen')
    if not game and args.method.replace('sf_scene', 'sf') not in sc['base']:
        print('[demo] scenario %d has no %s baseline: skipped' % (args.scenario, args.method))
        return
    tag = 's%d_%s%s_r%d' % (args.scenario, args.method,
                            '_nowait' if args.scenario == 3 and args.wait == 'never' else '', args.rep)
    out = os.environ['ATOM_OUT']
    log = open(os.path.join(out, tag + '.nodes.log'), 'w')
    with open('%s/ilq_solver/config/%s' % (SRC, sc['cfg'])) as f:
        cfg = yaml.safe_load(f)

    core = start(['roscore'], log)
    pred = None
    procs = []
    data = dict(scenario=args.scenario, method=args.method, rep=args.rep, wait=args.wait, rounds=[])
    try:
        for _ in range(100):
            if rosgraph.is_master_online():
                break
            time.sleep(0.2)
        rospy.init_node('run_rounds', disable_signals=True)
        rec = Recorder(args.scenario)
        scripts = '%s/%s/scripts' % (SRC, sc['pkg'])
        files = {n: '%s/%s' % (scripts, s) for n, s in sc['nodes'].items()}
        if args.sigma_side:
            with open(files['mpc']) as f:
                code = f.read()
            old = '    sigma_side = 0.66\n'
            if old not in code:
                raise SystemExit('sigma_side not found in ' + files['mpc'])
            files['mpc'] = os.path.join(tempfile.mkdtemp(), 'mpc_sigma.py')
            with open(files['mpc'], 'w') as f:
                f.write(code.replace(old, '    sigma_side = %s\n' % float(args.sigma_side)))

        def launch_prediction():
            env = dict(os.environ)
            if game:
                cmd = ['rosrun', 'ilq_solver', sc['solver'], '__name:=prediction']
            else:
                cmd = ['python3', '%s/%s' % (scripts, sc['base'][args.method.replace('sf_scene', 'sf')]),
                       '__name:=prediction']
                if args.method == 'sf_scene':
                    cmd.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sf_scene.py'))
                if args.method in ('trajectron', 'memonet'):
                    env['PYTHONPATH'] = '%s:%s/%s' % (env['PYTHONPATH'], scripts, args.method)
            return start(cmd, log, env)

        for rnd, values in enumerate(sc['rounds']):
            t0 = time.time()
            cfg.update(dict(zip(sc['keys'], values)))
            for k, v in cfg.items():
                rospy.set_param('/' + k, v)
            rospy.set_param('/trigger', False)
            rospy.set_param('/nodes_ready', 0)
            if pred is not None and args.method == 'frozen':
                stop(pred)
                pred = None
            if pred is None:
                pred = launch_prediction()
            before = dict(rec.n)
            procs = [start(['python3', s, '__name:=' + n], log) for n, s in files.items()]
            ok = connected('prediction', 60) and rec.wait(before, ('human', 'robot'), 20)
            time.sleep(1.5)

            def human():
                m = rec.last['human']
                if args.scenario == 2:
                    return [[m.agent1_traj.points[-1].x, m.agent1_traj.points[-1].y],
                            [m.agent2_traj.points[-1].x, m.agent2_traj.points[-1].y]]
                return [[m.points[-1].x, m.points[-1].y]]

            goal = np.array([cfg['x%d_goal' % sc['agent']], cfg['y%d_goal' % sc['agent']]])
            path = human_path(cfg) if args.scenario == 3 else None
            r = dict(round=rnd + 1, values=values, human=[human()], robot=[[rec.last['robot'].x, rec.last['robot'].y]],
                     pred=[], pred_robot=[], plan=[], params=[], moving=[], step_s=[], end='steps')
            if not ok:
                r['end'] = 'nodes did not connect'
            dist = [float(np.linalg.norm(np.array(r['robot'][0]) - goal))]
            moved = 0
            need = ['human', 'robot', 'pred', 'plan'] + (['params'] if game else [])
            while ok and len(r['robot']) <= sc['max_steps']:
                if args.scenario == 3:
                    go = may_move(args.wait, rnd, path, moved, r['human'][-1][0][0], r['robot'][-1][0])
                    rospy.set_param('/moving', go)
                    r['moving'].append(go)
                    moved += int(go)
                before = dict(rec.n)
                t1 = time.time()
                rospy.set_param('/trigger', True)
                # the human answers at once unless its path is exhausted
                if not (rec.wait(before, ['human'], 10) and rec.wait(before, need, 60)):
                    missing = [k for k in need if rec.n[k] <= before[k]]
                    r['end'] = 'human path ended' if 'human' in missing else 'timeout: no ' + ','.join(missing)
                    break
                r['step_s'].append(round(time.time() - t1, 2))
                r['human'].append(human())
                r['robot'].append([rec.last['robot'].x, rec.last['robot'].y])
                if args.scenario == 2:
                    g = rec.last['game']
                    r['pred'].append([pts(g.agent1_traj), pts(g.agent2_traj)])
                    r['pred_robot'].append(pts(g.agent3_traj))
                else:
                    r['pred'].append([pts(rec.last['pred'])])
                    if game:
                        r['pred_robot'].append(pts(rec.last['game'].agent2_traj))
                r['plan'].append(pts(rec.last['plan']))
                if game:
                    p = rec.last['params']
                    r['params'].append([getattr(p, k) for k in p.__slots__])
                time.sleep(0.25)
                rospy.set_param('/trigger', False)
                rospy.set_param('/nodes_ready', 0)
                time.sleep(0.35)
                dist.append(float(np.linalg.norm(np.array(r['robot'][-1]) - goal)))
                if args.scenario != 2 and dist[-1] <= 0.3:
                    r['end'] = 'goal'
                    break
                if args.scenario == 1 and dist[-2] < 1.0 and dist[-1] > dist[-2]:
                    r['end'] = 'passed goal'
                    break
            rospy.set_param('/trigger', False)
            r['goal_dist'] = dist
            for p in procs:
                stop(p)
            data['rounds'].append(r)
            with open(os.path.join(out, tag + '.json'), 'w') as f:
                json.dump(data, f)
            print('[demo] %s round %2d: %2d steps, %s, goal distance %.2f, params %s, %.0f s' % (
                tag, rnd + 1, len(r['robot']) - 1, r['end'], dist[-1],
                [round(x, 2) for x in r['params'][-1]] if r['params'] else '-', time.time() - t0))
            if pred.poll() is not None:
                print('[demo] %s: prediction node ended with code %s' % (tag, pred.returncode))
                pred = None
            elif r['end'].startswith('timeout') or not ok:
                print('[demo] %s: stopped, the prediction node may be blocked' % tag)
                break
    finally:
        for p in procs + ([pred] if pred else []) + [core]:
            stop(p)
        log.close()


if __name__ == '__main__':
    main()
