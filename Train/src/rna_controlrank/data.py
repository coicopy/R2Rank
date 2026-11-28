"""第1步：读取3164节点网络、RNA身份和类型；评估名单单独按需读取。"""
from .runtime import *

class Data:
    def __init__(self, device="cuda:0"):
        self.device = torch.device(device)
        with np.load(DATA / "network.npz") as archive:
            self.adjacency = archive["adjacency"].astype(bool)
            self.subgraphs = archive["subgraphs"].copy()
            self.sub_adj = archive["sub_adjacency"].copy()
            self.raw_ids = archive["compact_to_raw"].copy()
        self.nodes = len(self.adjacency)
        self.groups, self.size = self.subgraphs.shape
        self.mapping = pd.read_csv(DATA / "rna_mapping.csv").sort_values("compact_id")
        type_map = {kind: i for i, kind in enumerate(TYPES)}
        self.true_types = self.mapping.rna_type.map(type_map).to_numpy(dtype=np.int64)
        self.memberships = [[] for _ in range(self.nodes)]
        for group, row in enumerate(self.subgraphs):
            for local, node in enumerate(row):
                self.memberships[int(node)].append((group, local))
        self.asset_sha256 = hashlib.sha256((DATA / "network.npz").read_bytes()).hexdigest()
        self.source_sha256 = json.loads((DATA/'provenance.json').read_text(encoding='utf-8'))['legacy_checkpoint_source_fingerprints']
