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
