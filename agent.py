
from collections import deque

from cave import DELTA, HEADINGS, START
from knowledge import KnowledgeBase, neighbours

MOVES = ('fwd', 'turn_l', 'turn_r')


class LogicalAgent:

    def __init__(self, size=4, cautious=False, pit_count=None, max_risk=None):
        # max_risk=None is AIMA's rule: when stuck, walk into the nearest square that may be safe. With a number,
        # the agent walks into the least dangerous frontier square, and only if z3's model count gives it a
        # probability of death of at most max_risk; otherwise it goes home.
        self.size, self.cautious, self.pit_count, self.max_risk = size, cautious, pit_count, max_risk
        self.reset()

    def reset(self):
        self.kb = KnowledgeBase(self.size, self.pit_count)
        self.pos, self.heading = START, 'east'
        self.has_gold = self.has_shot = False
        self.visited = set()
        self.plan = []                  # the actions still to execute
        self.goal = None                # why the current plan was made: glitter, explore, shoot, risk, leave
        self.shot_line = None           # the squares the arrow flew through, until its result is told
        self.risky = []                 # squares entered without a proof that they were safe
        self.danger = {}                # frontier square -> probability of death, when this action computed it

    def act(self, sensors):
        self.danger = {}
        if self.shot_line is not None:
            self.kb.shot(self.shot_line, 'scream' in sensors)
            self.shot_line = None
        if self.pos not in self.visited:
            self.visited.add(self.pos)
            self.kb.perceive(self.pos, 'breeze' in sensors, 'stench' in sensors)
        if 'glitter' in sensors and not self.has_gold:
            self.plan, self.goal = ['grab'] + self.route({START}, self.safe_squares()) + ['climb'], 'glitter'
        if not self.plan:
            self.plan, self.goal = self.decide()
        action = self.plan.pop(0)
        self.execute(action)
        return action

    def decide(self):
        frontier = {n for v in self.visited for n in neighbours(v, self.size) if n not in self.visited}
        safe = self.safe_squares(frontier)
        if targets := frontier & safe:
            return self.route(targets, safe), 'explore'
        if not self.has_shot and self.kb.wumpus_alive:
            targets = {sq for sq in frontier if self.kb.pit(sq) is False and self.kb.wumpus(sq) is not False}
            if targets:
                plan = self.search(lambda sq, h: not targets.isdisjoint(self.line(sq, h)), safe)
                return plan + ['shoot'], 'shoot'
        if not self.cautious:
            if targets := {sq for sq in frontier if self.kb.possible(self.kb.ok(sq))}:
                if self.max_risk is None:
                    return self.route(targets, safe | targets), 'risk'
                self.danger = self.kb.danger(frontier, self.visited)
                lowest = min(self.danger[sq] for sq in targets)
                if lowest <= self.max_risk:
                    targets = {sq for sq in targets if self.danger[sq] <= lowest + 1e-9}
                    return self.route(targets, safe | targets), 'risk'
        return self.route({START}, safe) + ['climb'], 'leave'

    def safe_squares(self, frontier=()):
        return self.visited | {sq for sq in frontier if self.kb.safe(sq)}

    def execute(self, action):
        if action == 'fwd':
            dx, dy = DELTA[self.heading]
            self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            if self.pos not in self.visited and not self.kb.safe(self.pos):
                self.risky.append(self.pos)
        elif action in ('turn_l', 'turn_r'):
            self.heading = HEADINGS[(HEADINGS.index(self.heading) + (1 if action == 'turn_l' else -1)) % 4]
        elif action == 'grab':
            self.has_gold = True
        elif action == 'shoot':
            self.has_shot, self.shot_line = True, self.line(self.pos, self.heading)

    # ---- planning --------------------------------------------------------------------------------------

    def route(self, goals, allowed):
        return self.search(lambda square, heading: square in goals, allowed)

    def search(self, is_goal, allowed):
        start = (self.pos, self.heading)
        if is_goal(*start):
            return []
        parent = {start: None}
        queue = deque([start])
        while queue:
            state = queue.popleft()
            for action in MOVES:
                new = self.result(state, action)
                if new is None or new in parent or new[0] not in allowed:
                    continue
                parent[new] = (state, action)
                if is_goal(*new):
                    plan = []
                    while parent[new] is not None:
                        new, action = parent[new]
                        plan.append(action)
                    return plan[::-1]
                queue.append(new)
        raise RuntimeError(f'no route from {start}')    # cannot happen: every goal is next to a visited square

    def result(self, state, action):
        (x, y), heading = state
        if action == 'fwd':
            dx, dy = DELTA[heading]
            square = (x + dx, y + dy)
            return (square, heading) if 1 <= square[0] <= self.size and 1 <= square[1] <= self.size else None
        turn = 1 if action == 'turn_l' else -1
        return (x, y), HEADINGS[(HEADINGS.index(heading) + turn) % 4]

    def line(self, square, heading):
        dx, dy = DELTA[heading]
        squares = []
        x, y = square[0] + dx, square[1] + dy
        while 1 <= x <= self.size and 1 <= y <= self.size:
            squares.append((x, y))
            x, y = x + dx, y + dy
        return squares
