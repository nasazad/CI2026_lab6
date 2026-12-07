
import argparse
import random
import time
from collections import deque
from functools import reduce
from operator import and_, or_
from types import SimpleNamespace

import z3

from agent import LogicalAgent
from cave import SENSORS, START, Cave
from knowledge import KnowledgeBase, neighbours

# What the agent perceives on each square of the slide's cave, top row (y = 4) first (as in Lab 5).
SLIDE = [['stench', '-', 'breeze', 'PIT'],
         ['WUMPUS', 'breeze stench glitter', 'PIT', 'breeze'],
         ['stench', '-', 'breeze', '-'],
         ['-', 'breeze', 'PIT', 'breeze']]
LAB5_BEST = 988                     # Lab 5: 12 actions, by an agent written or trained for this cave
MAX_RISK = 0.3                      # the least-risk agent only enters a square that kills with probability <= 0.3
SIZE = 4
SQUARES = [(x, y) for y in range(1, SIZE + 1) for x in range(1, SIZE + 1)]

GENERATORS = {
    'aima': ("AIMA's caves: the Wumpus and the gold anywhere but the start, every other square a pit "
             "with probability 0.2", None),
    'three': ('Three pits, none on the Wumpus or the gold; the agent is told there are 3', 3),
}


def show(square):
    return f'({square[0]},{square[1]})'


def check_cave():
    rows = Cave().percept_map()
    assert rows == SLIDE, rows
    for y, row in zip(range(SIZE, 0, -1), rows):
        print(f'  y={y}  ' + ' | '.join(f'{cell:21}' for cell in row))
    print('        ' + ''.join(f'x={x:<22}' for x in range(1, SIZE + 1)))


def show_knowledge_base():
    z3.set_option(max_width=1000)                   # one line per sentence
    kb = KnowledgeBase()
    assertions = list(kb.solver.assertions())
    shown = [a for a in assertions if str(a).split(' ')[0] in ('B_1_1', 'B_2_1', 'B_2_2', 'S_2_2')]
    print(f'  {len(assertions)} sentences: a breeze rule and a stench rule for each of the {len(SQUARES)} '
          f'squares, then the Wumpus count and the safe start. For example:')
    for sentence in shown + assertions[-4:]:
        print(f'    {sentence}')


class ModelChecker:

    def __init__(self, pit_count=None):
        self.pit_count = pit_count
        self.bit = {square: 1 << i for i, square in enumerate(SQUARES)}
        self.near = {square: neighbours(square, SIZE) for square in SQUARES}
        self.near_bits = {square: sum(self.bit[n] for n in self.near[square]) for square in SQUARES}
        start = self.bit[START]
        self.layouts = [m for m in range(1 << len(SQUARES))
                        if not m & start and (pit_count is None or m.bit_count() == pit_count)]
        self.wumpus = [square for square in SQUARES if square != START]
        self.alive, self.applied = True, 0

    def update(self, log):
        for entry in log[self.applied:]:
            if entry[0] == 'perceive':
                _, square, breeze, stench = entry
                bit, near = self.bit[square], self.near_bits[square]
                self.layouts = [m for m in self.layouts if not m & bit and bool(m & near) == breeze]
                if stench is not None:
                    self.wumpus = [w for w in self.wumpus if w != square and (w in self.near[square]) == stench]
            else:
                _, line, scream = entry
                self.wumpus = [w for w in self.wumpus if (w in line) == scream]
                self.alive = self.alive and not scream
        self.applied = len(log)
        assert self.layouts and self.wumpus, 'no cave agrees with the percepts'
        self.some_pit = reduce(or_, self.layouts, 0)
        self.every_pit = reduce(and_, self.layouts, (1 << len(SQUARES)) - 1)

    def caves(self):
        return len(self.layouts) * len(self.wumpus)

    def pit(self, square):
        bit = self.bit[square]
        return True if self.every_pit & bit else (None if self.some_pit & bit else False)

    def wumpus_at(self, square):
        return True if self.wumpus == [square] else (None if square in self.wumpus else False)

    def danger(self, square, prior=0.2):
        # The same probability by brute force: every pit layout weighted by its prior, the Wumpus uniform
        bit, others = self.bit[square], len(SQUARES) - 1
        total = with_pit = 0.0
        for m in self.layouts:
            pits = m.bit_count()
            weight = 1.0 if self.pit_count is not None else prior ** pits * (1 - prior) ** (others - pits)
            total += weight
            if m & bit:
                with_pit += weight
        wumpus = (square in self.wumpus) / len(self.wumpus) if self.alive else 0.0
        return 1 - (1 - with_pit / total) * (1 - wumpus)

    def compare(self, kb):
        self.update(kb.log)
        for square in SQUARES:
            pit, wumpus = self.pit(square), self.wumpus_at(square)
            safe = pit is False and (not self.alive or wumpus is False)
            maybe_safe = pit is not True and (not self.alive or wumpus is not True)
            got = (kb.pit(square), kb.wumpus(square), kb.entails(kb.ok(square)), kb.possible(kb.ok(square)))
            assert got == (pit, wumpus, safe, maybe_safe), (square, got, (pit, wumpus, safe, maybe_safe))


def knowledge_rows(agent, square, seen):
    rows = []
    for y in range(SIZE, 0, -1):
        cells = []
        for x in range(1, SIZE + 1):
            here = (x, y)
            if here in agent.visited:
                letters = [name[0] for name in ('breeze', 'stench', 'glitter') if name in seen[here]]
                cells.append(' '.join(['A' if here == square else 'V'] + letters))
            else:
                wumpus = agent.kb.wumpus(here) if agent.kb.wumpus_alive else False
                marks = [f'{kind}{"!" if value else "?"}'
                         for kind, value in (('P', agent.kb.pit(here)), ('W', wumpus)) if value is not False]
                cells.append(' '.join(marks) or 'ok')
        rows.append(cells)
    return rows


def proven_now(agent):
    kb = agent.kb
    return (frozenset(sq for sq in SQUARES if sq not in agent.visited and kb.safe(sq)),
            frozenset(sq for sq in SQUARES if kb.pit(sq)),
            frozenset(sq for sq in SQUARES if kb.wumpus(sq)))


def run_episode(agent, cave, checker=None, trace=None, max_actions=1000):
    sensors, score = cave.reset(), 0
    agent.reset()
    seen, before = {}, (frozenset(), frozenset(), frozenset())
    for t in range(1, max_actions + 1):
        square, heading, told = cave.pos, cave.heading, len(agent.kb.log)
        seen.setdefault(square, sensors)
        action = agent.act(sensors)
        new = len(agent.kb.log) > told
        if checker is not None and new:
            checker.compare(agent.kb)
        if checker is not None and agent.danger:
            checker.update(agent.kb.log)
            for sq, p in agent.danger.items():
                assert abs(p - checker.danger(sq)) < 1e-9, (sq, p, checker.danger(sq))
        record = SimpleNamespace(t=t, square=square, heading=heading, sensors=sensors, action=action,
                                 goal=agent.goal, rows=None, caves=None, learned='')
        if trace is not None and new:
            now = proven_now(agent)
            learned = [(label, sorted(now[i] - before[i])) for i, label in enumerate(('safe', 'pit', 'Wumpus'))]
            record.learned = '; '.join(f'{label} ' + ' '.join(map(show, squares))
                                       for label, squares in learned if squares) or '-'
            record.rows, before = knowledge_rows(agent, square, seen), now
            record.caves = checker.caves() if checker is not None else None
        sensors, reward, done = cave.step(action)
        score += reward
        record.reward = reward
        if trace is not None:
            trace.append(record)
        assert 'bump' not in sensors                                    # the agent never walks into a wall
        assert (agent.pos, agent.heading) == (cave.pos, cave.heading)   # dead reckoning matches the cave
        if done:
            check_episode(agent, cave)
            return score, t
    raise RuntimeError(f'no end after {max_actions} actions')


def check_episode(agent, cave):
    for (kind, square), value in agent.kb.facts.items():
        truth = square in cave.pits if kind == 'P' else square == cave.wumpus
        assert value == truth, (kind, square, value)
    if cave.dead:
        assert not agent.cautious and agent.risky and agent.risky[-1] == cave.pos


def print_trace(trace):
    width = max(len(' '.join(s for s in SENSORS if s in r.sensors)) for r in trace)
    print(f"    t  square  facing  {'sensors':{width}}  action  plan     reward  new facts proven by z3")
    for r in trace:
        sensors = ' '.join(s for s in SENSORS if s in r.sensors) or '-'
        print(f'   {r.t:>2}  {show(r.square)}   {r.heading:6}  {sensors:{width}}  {r.action:6}  {r.goal:7}  '
              f'{r.reward:+6d}  {r.learned}')


def print_maps(trace, per_line=3, cell=7):
    steps = [r for r in trace if r.rows is not None]
    block = SIZE * (cell + 1) + 4
    for i in range(0, len(steps), per_line):
        group = steps[i:i + per_line]
        print('    ' + ''.join(f'{f"t={r.t} at {show(r.square)}: {r.caves:,} caves":{block}}' for r in group))
        for y in range(SIZE):
            print('    ' + ''.join(f'{"|".join(f"{c:^{cell}}" for c in r.rows[y]):{block}}' for r in group))
        print()


def slides_cave():
    cave, agent, checker, trace = Cave(), LogicalAgent(), ModelChecker(), []
    score, actions = run_episode(agent, cave, checker, trace)
    print_trace(trace)
    print(f'\n  Score: {score} in {actions} actions. Lab 5, whose agent was written or trained for this cave, '
          f'scores {LAB5_BEST} in 12.\n')
    print('  What the agent knows after each new square, and how many caves (pit layout + Wumpus square)')
    print('  still agree with what it perceived. A agent, V visited, b s g breeze stench glitter,')
    print('  P!/W! pit/Wumpus proven (entailment), P?/W? possible (satisfiable), ok proven safe:\n')
    print_maps(trace)
    found = agent.kb.consequences()
    asked = {(kind, square): value for kind in 'PW' for square in SQUARES
             if (value := (agent.kb.pit if kind == 'P' else agent.kb.wumpus)(square)) is not None}
    assert found == asked, (found, asked)
    true = ', '.join(f'{"pit" if kind == "P" else "Wumpus"} {show(square)}'
                     for (kind, square), value in sorted(found.items()) if value)
    print(f'  Solver.consequences([], P + W) finds the same {len(found)} facts as the push/pop questions '
          f'({len(found) - sum(found.values())} absences, and {true}).')
    assert agent.kb.facts and cave.escaped and cave.has_gold


def random_cave(rng, kind):
    squares = [square for square in SQUARES if square != START]
    if kind == 'aima':
        wumpus, gold = rng.choice(squares), rng.choice(squares)
        pits = [square for square in squares if rng.random() < 0.2]
    else:
        wumpus = rng.choice(squares)
        gold = rng.choice([square for square in squares if square != wumpus])
        pits = rng.sample([square for square in squares if square not in (wumpus, gold)], 3)
    return Cave(wumpus=wumpus, gold=gold, pits=pits, size=SIZE)


def pit_free_region(pits):
    seen, queue = {START}, deque([START])
    while queue:
        for n in neighbours(queue.popleft(), SIZE):
            if n not in seen and n not in pits:
                seen.add(n)
                queue.append(n)
    return seen


def gold_reachable(cave):
    return cave.gold_square in pit_free_region(cave.pits)


def unwinnable_aima():
    others = [square for square in SQUARES if square != START]
    in_pit = walled = 0.0
    for mask in range(1 << len(others)):
        pits = {square for i, square in enumerate(others) if mask >> i & 1}
        weight = 0.2 ** len(pits) * 0.8 ** (len(others) - len(pits)) / len(others)
        region = pit_free_region(pits)
        in_pit += weight * len(pits)
        walled += weight * sum(square not in pits and square not in region for square in others)
    return in_pit, walled


def evaluate(caves, cautious, pit_count, checked, max_risk=None):
    s = SimpleNamespace(won=0, out=0, pit=0, eaten=0, risks=0, shots=0, kills=0, score=0, actions=0,
                        won_reachable=0, seconds=time.perf_counter())
    for i, cave in enumerate(caves):
        agent = LogicalAgent(SIZE, cautious=cautious, pit_count=pit_count, max_risk=max_risk)
        score, actions = run_episode(agent, cave, ModelChecker(pit_count) if i < checked else None)
        won = cave.escaped and cave.has_gold
        s.won += won
        s.won_reachable += won and gold_reachable(cave)
        s.out += cave.escaped and not cave.has_gold
        s.pit += cave.dead and cave.pos in cave.pits
        s.eaten += cave.dead and cave.pos not in cave.pits
        s.risks += len(agent.risky)
        s.shots += agent.has_shot
        s.kills += not cave.wumpus_alive
        s.score += score
        s.actions += actions
    s.seconds = time.perf_counter() - s.seconds
    return s


def random_caves(n, checked, seed, max_risk=MAX_RISK):
    policies = (('AIMA (risks)', False, None), (f'risk <= {max_risk:g}', False, max_risk), ('cautious', True, None))
    for kind, (title, pit_count) in GENERATORS.items():
        rng = random.Random(f'{kind}-{seed}')
        caves = [random_cave(rng, kind) for _ in range(n)]
        reachable = sum(map(gold_reachable, caves))
        print(f'  {title}.')
        if kind == 'aima':
            in_pit, walled = unwinnable_aima()
            print(f'  Exactly {100 * (in_pit + walled):.1f}% of these caves cannot be won: the gold is in a pit '
                  f'({100 * in_pit:.1f}%) or walled in by pits ({100 * walled:.1f}%).')
        print(f'  {n} caves (seed {seed}); the gold can be reached through pit-free squares in {reachable} '
              f'({100 * reachable / n:.1f}%).')
        print('    policy        gold & out  out, no gold  died: pit  died: Wumpus  mean score  mean actions  '
              'shot  killed  risky moves  fatal  gold if reachable   time')
        for name, cautious, risk in policies:
            s = evaluate(caves, cautious, pit_count, checked, risk)
            assert not cautious or s.pit + s.eaten == 0
            deaths = s.pit + s.eaten
            fatal = f'{100 * deaths / s.risks:4.0f}%' if s.risks else '    -'
            print(f'    {name:12}  {100 * s.won / n:9.1f}%  {100 * s.out / n:11.1f}%  {100 * s.pit / n:8.1f}%  '
                  f'{100 * s.eaten / n:11.1f}%  {s.score / n:10.1f}  {s.actions / n:12.1f}  '
                  f'{100 * s.shots / n:3.0f}%  {100 * s.kills / n:5.0f}%  {s.risks / n:11.2f}  {fatal}  '
                  f'{100 * s.won_reachable / max(reachable, 1):16.1f}%  {s.seconds:4.0f} s')
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--caves', type=int, help='random caves per generator (default 1000, quick 200)')
    parser.add_argument('--check', type=int, help='caves per generator and policy also compared with model '
                                                  'checking (default 50, quick 10)')
    parser.add_argument('--seed', type=int, default=0, help='seed of the random caves (default 0)')
    parser.add_argument('--quick', action='store_true', help='fewer caves')
    parser.add_argument('--max-risk', type=float, default=MAX_RISK,
                        help=f'highest probability of death the least-risk agent accepts (default {MAX_RISK})')
    args = parser.parse_args()
    n = args.caves or (200 if args.quick else 1000)
    checked = args.check if args.check is not None else (10 if args.quick else 50)
    started = time.perf_counter()

    print('The cave (what the agent perceives on each square):')
    check_cave()
    print('Check passed: the percept map is the slide\'s.\n')

    print('=== The knowledge base ===')
    show_knowledge_base()
    print()

    print("=== The slides' cave ===")
    slides_cave()
    print('Checks passed: z3 agrees with model checking after every new square, and with Solver.consequences.\n')

    print(f'=== Random caves: {n} per generator, the first {checked} also checked against model checking ===')
    random_caves(n, checked, args.seed, args.max_risk)
    print('Checks passed: z3 agrees with model checking, every fact the agents proved is true in the cave, '
          'deaths\nhappen only on squares entered without a proof of safety, the cautious agent never dies, and '
          "z3's model\ncount gives the same probabilities of death as brute-force model checking.")
    print(f'Total time: {time.perf_counter() - started:.0f} s')


if __name__ == '__main__':
    main()
