"""
Minimal local "LangGraph-like" core used only for this project.
Provides StateGraph and Node primitives so the project doesn't depend on an external package.
This is intentionally small and synchronous: nodes are callables that accept a single `context` dict
and may update it. The graph executes nodes in the registered order.
"""
from typing import Callable, Dict, List, Optional

NodeFn = Callable[[Dict], Optional[Dict]]

class StateGraph:
    def __init__(self, name: str = "graph"):
        self.name = name
        self._nodes: Dict[str, NodeFn] = {}
        self._order: List[str] = []

    def add_node(self, name: str, fn: NodeFn):
        if name in self._nodes:
            raise ValueError(f"Node {name} already exists")
        self._nodes[name] = fn
        self._order.append(name)

    def run(self, context: Dict):
        # Each node receives the same context dict and may modify it.
        for name in self._order:
            fn = self._nodes[name]
            # Nodes may return a dict to merge back into context (optional)
            result = fn(context)
            if isinstance(result, dict):
                context.update(result)
        return context

    def node_names(self) -> List[str]:
        return list(self._order)

    def compile_to_py(self, path: str, entrypoint: str = "run"):
        """Emit a tiny runnable Python file that imports this project's graph and runs it.
        This is a convenience to produce a standalone `app.py` for the compiled graph.
        The serialized file will import `graph.build_graph` and execute it.
        """
        content = f"""
# Auto-generated compiled graph runner
import argparse
from graph import build_graph

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Compiled LangGraph app')
    p.add_argument('--input', '-i', required=True)
    p.add_argument('--mode', '-m', choices=('rule','ml'), default='rule')
    p.add_argument('--rules', '-r')
    p.add_argument('--train', '-t')
    p.add_argument('--model-in')
    p.add_argument('--model-out')
    p.add_argument('--output', '-o', required=True)
    args = p.parse_args()

    ctx = dict(
        input_path=args.input,
        mode=args.mode,
        rules_path=args.rules,
        train_path=args.train,
        model_in=args.model_in,
        model_out=args.model_out,
        output_path=args.output,
    )

    g = build_graph()
    g.run(ctx)
"""
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return path
