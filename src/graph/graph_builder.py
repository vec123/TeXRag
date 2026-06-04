import json
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
from src.parsing.tex_parser import LaTeXChunk
from src.agents.agent_core import call_model


@dataclass
class GraphNode:
    node_id: str
    text: str
    doc_id: str
    section_hierarchy: List[str]
    label_tags: List[str]
    token_count: int


@dataclass
class GraphEdge:
    source_id: str
    target_id: str
    edge_type: str
    weight: float
    description: str


class GraphBuilder:
    def __init__(self, use_semantic_edges: bool = False, verbose: bool = False):
        self.use_semantic_edges = use_semantic_edges
        self.verbose = verbose
        self.nodes, self.edges = {}, []
        self.label_to_chunk = {}

    def add_chunks(self, chunks: List[LaTeXChunk], doc_id: str) -> None:
        for chunk in chunks:
            node = GraphNode(chunk.chunk_id, chunk.text, doc_id, chunk.section_hierarchy, chunk.label_tags, chunk.token_count)
            self.nodes[chunk.chunk_id] = node
            for label in chunk.label_tags:
                self.label_to_chunk[label] = chunk.chunk_id
                if self.verbose:
                    print(f"Adding chunk {chunk.chunk_id} with labels: {chunk.label_tags}")

    def build_explicit_ref_edges(self, chunks: List[LaTeXChunk]) -> List[GraphEdge]:
        edges = []
        for chunk in chunks:
            for ref_tag in chunk.ref_tags:
                target_id = self.label_to_chunk.get(ref_tag)
                if target_id and target_id != chunk.chunk_id:
                    edges.append(GraphEdge(chunk.chunk_id, target_id, "ref", 1.0, f"References {ref_tag}"))
                    if self.verbose: print(f"  ✓ Ref: {chunk.chunk_id} → {target_id}")
        return edges

    def build_hierarchical_edges(self, chunks: List[LaTeXChunk]) -> List[GraphEdge]:
        edges = []
        section_groups = defaultdict(list)
        for chunk in chunks:
            section_groups[tuple(chunk.section_hierarchy[:-1] if chunk.section_hierarchy else [])].append(chunk)
        for section_chunks in section_groups.values():
            for i in range(len(section_chunks) - 1):
                edges.append(GraphEdge(section_chunks[i].chunk_id, section_chunks[i+1].chunk_id, "section_hierarchy", 0.8, "Sequential chunks"))
        return edges

    def build_semantic_edges(self, chunks: List[LaTeXChunk], max_edges: int = 3) -> List[GraphEdge]:
        if not self.use_semantic_edges: return []
        edges, chunks_list = [], list(chunks)
        for i in range(len(chunks_list)):
            for j in range(i + 1, min(i + max_edges + 1, len(chunks_list))):
                response = call_model(f"Chunk A:\n{chunks_list[i].text[:300]}...\n\nChunk B:\n{chunks_list[j].text[:300]}...",
                    "Determine if related: 'RELATED: [type]' or 'NONE'. Types: extends, contrasts, depends_on, exemplifies")
                if "RELATED:" in response:
                    rel_type = response.split("RELATED:")[1].strip()
                    edges.append(GraphEdge(chunks_list[i].chunk_id, chunks_list[j].chunk_id, "semantic", 0.6, f"Semantic: {rel_type}"))
        return edges

    def build_graph(self, all_chunks: Dict[str, List[LaTeXChunk]], build_semantic: bool = False) -> Tuple[Dict, List]:
        self.use_semantic_edges = build_semantic
        self.nodes.clear(), self.edges.clear(), self.label_to_chunk.clear()

        print("🔗 Building knowledge graph...")
        for doc_id, chunks in all_chunks.items():
            self.add_chunks(chunks, doc_id)
        print(f"📌 {len(self.nodes)} nodes")

        all_edges = []
        print("🔍 Building ref edges...")
        for chunks in all_chunks.values():
            all_edges.extend(self.build_explicit_ref_edges(chunks))
        print("📊 Building hierarchy edges...")
        for chunks in all_chunks.values():
            all_edges.extend(self.build_hierarchical_edges(chunks))
        if build_semantic:
            print("🧠 Building semantic edges...")
            for chunks in all_chunks.values():
                all_edges.extend(self.build_semantic_edges(chunks))

        self.edges = all_edges
        print(f"✨ {len(self.nodes)} nodes, {len(self.edges)} edges")
        return self.nodes, self.edges

    def export_to_json(self, output_path: str) -> None:
        graph_data = {
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self.edges],
            "stats": {"num_nodes": len(self.nodes), "num_edges": len(self.edges), "edge_types": {}}
        }
        for edge in self.edges:
            graph_data["stats"]["edge_types"][edge.edge_type] = graph_data["stats"]["edge_types"].get(edge.edge_type, 0) + 1
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)
        print(f"💾 Graph exported to {output_path}")

    def get_neighbors(self, node_id: str, edge_type: str = None) -> List[str]:
        return [e.target_id for e in self.edges if e.source_id == node_id and (edge_type is None or e.edge_type == edge_type)]
