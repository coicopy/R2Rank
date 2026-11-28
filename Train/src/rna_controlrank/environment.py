"""第2步：零强迫环境与副本模拟。保留N50成员顺序和局部传播范围。"""
from .runtime import *

class Environment:
    """Same final propagation states as membership-ordered local zero forcing; reward is actual count.

    Keeps the selected-subgraph source restriction, membership order,
    synchronous force discovery and len1/len2 stopping semantics. It does not
    replace that scope with a global zero-forcing closure.
    """
    def __init__(self, data):
        self.data = data
        self.reset()

    def _refresh(self):
        states = np.where(self.black, 1., -1.).astype(np.float32)
        self.current_state = torch.as_tensor(states[None], device=self.data.device)
        self.sub_node_state = torch.as_tensor(states[self.data.subgraphs], device=self.data.device)
        self.subgraph_control = torch.as_tensor(self.black[self.data.subgraphs].all(axis=1), device=self.data.device)

    def reset(self):
        self.black = np.zeros(self.data.nodes, dtype=bool)
        self._refresh()
        return self.current_state

    def _propagate(self, group):
        core = self.data.subgraphs[group]
        len1 = int(self.black[core].sum())
        len2 = -1
        while len1 != len2:
            len1 = len2
            sources = core[self.black[core]]
            white_edges = self.data.adjacency[sources] & ~self.black
            force_rows = np.count_nonzero(white_edges, axis=1) == 1
            if not force_rows.any():
                return
            targets = white_edges[force_rows].argmax(axis=1)
            self.black[targets] = True
            len2 = int(self.black[core].sum())

    def step(self, group, local):
        node = int(self.data.subgraphs[group, local])
        if self.black[node]:
            raise ValueError("Attempt to select an already controlled RNA")
        before = int(self.black.sum())
        self.black[node] = True
        for other, _ in self.data.memberships[node]:
            self._propagate(other)
        reward = int(self.black.sum()) - before
        self._refresh()
        return reward, bool(self.black[self.data.subgraphs[group]].all()), bool(self.black.all())


class Simulator(Environment):
    def _refresh(self):
        self.current_state = None

    def transition(self, black, node):
        self.black = black.copy()
        group, local = self.data.memberships[int(node)][0]
        gain, _, done = self.step(group, local)
        return self.black.copy(), gain, done

