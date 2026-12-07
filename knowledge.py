
import math

import z3

from cave import DELTA, START


def neighbours(square, size=4):
    x, y = square
    return [(x + dx, y + dy) for dx, dy in DELTA.values() if 1 <= x + dx <= size and 1 <= y + dy <= size]


class KnowledgeBase:

    def __init__(self, size=4, pit_count=None):
        self.size, self.pit_count = size, pit_count
        self.squares = [(x, y) for y in range(1, size + 1) for x in range(1, size + 1)]
        self.P, self.W, self.B, self.S = ({(x, y): z3.Bool(f'{kind}_{x}_{y}') for x, y in self.squares}
                                          for kind in 'PWBS')
        self.wumpus_alive = True
        self.log = []                  # what the agent told, in order: read by the model-checking check
        self.facts = {}                # ('P' or 'W', square) -> the value the knowledge base entails
        self._undecided = {}           # ('P' or 'W', square) -> len(log) when it was last undecided
        self.solver = z3.Solver()
        for square in self.squares:
            near = neighbours(square, size)
            self.solver.add(self.B[square] == z3.Or([self.P[n] for n in near]),
                            self.S[square] == z3.Or([self.W[n] for n in near]))
        wumpus = list(self.W.values())
        self.solver.add(z3.AtLeast(*wumpus, 1), z3.AtMost(*wumpus, 1))
        self.solver.add(z3.Not(self.P[START]), z3.Not(self.W[START]))
        if pit_count is not None:
            self.solver.add(z3.PbEq([(p, 1) for p in self.P.values()], pit_count))

    # ---- TELL ----------------------------------------------------------------------------------------

    def perceive(self, square, breeze, stench):
        self.solver.add(z3.Not(self.P[square]), self.B[square] if breeze else z3.Not(self.B[square]))
        if self.wumpus_alive:
            self.solver.add(z3.Not(self.W[square]), self.S[square] if stench else z3.Not(self.S[square]))
        self.log.append(('perceive', square, breeze, stench if self.wumpus_alive else None))

    def shot(self, line, scream):
        if scream:
            self.solver.add(z3.Or([self.W[square] for square in line]))
            self.wumpus_alive = False
        else:
            self.solver.add(*[z3.Not(self.W[square]) for square in line])
        self.log.append(('shot', tuple(line), scream))

    # ---- ASK -----------------------------------------------------------------------------------------

    def possible(self, sentence):
        self.solver.push()
        self.solver.add(sentence)
        result = self.solver.check()
        self.solver.pop()
        if result == z3.unknown:
            raise RuntimeError(f'z3 cannot decide {sentence}')
        return result == z3.sat

    def entails(self, sentence):
        return not self.possible(z3.Not(sentence))

    def ok(self, square):
        if self.wumpus_alive:
            return z3.And(z3.Not(self.P[square]), z3.Not(self.W[square]))
        return z3.Not(self.P[square])

    def pit(self, square):
        return self._literal('P', square)

    def wumpus(self, square):
        return self._literal('W', square)

    def safe(self, square):
        return self.pit(square) is False and (not self.wumpus_alive or self.wumpus(square) is False)

    def _literal(self, kind, square):
        key = (kind, square)
        if key in self.facts:                       # the knowledge base only grows: a proof stays valid
            return self.facts[key]
        if self._undecided.get(key) == len(self.log):
            return None                             # nothing was told since the last time it was undecided
        symbol = (self.P if kind == 'P' else self.W)[square]
        if self.entails(symbol):
            self.facts[key] = True
        elif self.entails(z3.Not(symbol)):
            self.facts[key] = False
        else:
            self._undecided[key] = len(self.log)
            return None
        return self.facts[key]

    def danger(self, frontier, visited, prior=0.2):
        """Probability of dying on each frontier square (AIMA 13.6), by enumerating the models of the KB.

        Only the frontier's P and W are enumerated (each model is blocked and the solver asked again). The other
        unknown squares appear in no percept: their pits sum out with the 0.2 prior (or, when the number of pits
        is known, hold the remaining ones in comb(len(deep), rest) ways), and the Wumpus, uniform over the
        squares, can be in any of the deep squares that z3 still allows."""
        frontier = sorted(frontier)
        deep = [sq for sq in self.squares if sq not in visited and sq not in frontier]
        symbols = [self.P[sq] for sq in frontier] + [self.W[sq] for sq in frontier if self.wumpus_alive]
        deep_wumpus = sum(self.possible(self.W[sq]) for sq in deep) if self.wumpus_alive else 0
        total, deadly = 0.0, dict.fromkeys(frontier, 0.0)
        self.solver.push()
        while (result := self.solver.check()) == z3.sat:
            model = self.solver.model()
            value = {s: model.eval(s, model_completion=True) for s in symbols}
            pits = {sq for sq in frontier if z3.is_true(value[self.P[sq]])}
            wumpus = {sq for sq in frontier if self.wumpus_alive and z3.is_true(value[self.W[sq]])}
            if self.pit_count is None:
                weight = prior ** len(pits) * (1 - prior) ** (len(frontier) - len(pits))
            else:
                weight = math.comb(len(deep), self.pit_count - len(pits))
            if self.wumpus_alive and not wumpus:
                weight *= deep_wumpus                   # the Wumpus is in one of the deep squares
            total += weight
            for square in pits | wumpus:
                deadly[square] += weight
            self.solver.add(z3.Or([s != v for s, v in value.items()]))
        self.solver.pop()
        if result == z3.unknown:
            raise RuntimeError('z3 cannot enumerate the models')
        return {square: deadly[square] / total for square in frontier}

    def consequences(self):
        result, implied = self.solver.consequences([], list(self.P.values()) + list(self.W.values()))
        assert result == z3.sat, result
        found = {}
        for implication in implied:                 # Implies(True, P_3_1) or Implies(True, Not(W_2_2))
            literal = implication.arg(1)
            value = not z3.is_not(literal)
            kind, x, y = str(literal.arg(0) if z3.is_not(literal) else literal).split('_')
            found[(kind, (int(x), int(y)))] = value
        return found
