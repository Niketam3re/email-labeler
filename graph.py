from langgraph_core import StateGraph
from utils import load_json, save_json, DEFAULT_RULES, build_rules_from_file, apply_rule_labels, train_ml_model, predict_ml
import pickle


def build_graph():
    g = StateGraph('email_labeler')

    def load_input(ctx):
        path = ctx.get('input_path')
        ctx['emails'] = load_json(path)
        return {'emails': ctx['emails']}

    def rule_label(ctx):
        if ctx.get('mode') != 'rule':
            return
        rules = DEFAULT_RULES.copy()
        if ctx.get('rules_path'):
            rules = build_rules_from_file(ctx['rules_path'])
        emails = ctx['emails']
        for e in emails:
            e['predicted_labels'] = apply_rule_labels(e, rules)
        ctx['emails'] = emails
        return {'emails': emails}

    def ml_train_or_load(ctx):
        if ctx.get('mode') != 'ml':
            return
        model = None
        if ctx.get('model_in'):
            with open(ctx['model_in'], 'rb') as f:
                model = pickle.load(f)
        elif ctx.get('train_path'):
            model = train_ml_model(ctx['train_path'])
            if ctx.get('model_out'):
                with open(ctx['model_out'], 'wb') as f:
                    pickle.dump(model, f)
        ctx['model'] = model
        return {'model': model}

    def ml_predict(ctx):
        if ctx.get('mode') != 'ml':
            return
        model = ctx.get('model')
        if model is None:
            raise RuntimeError('No ML model available')
        emails = ctx['emails']
        preds = predict_ml(model, emails)
        for e, lbl in zip(emails, preds):
            e['predicted_labels'] = [lbl] if lbl else ['uncategorized']
        ctx['emails'] = emails
        return {'emails': emails}

    def save_output(ctx):
        out = ctx.get('output_path')
        save_json(out, ctx['emails'])
        return {'output_path': out}

    g.add_node('load_input', load_input)
    g.add_node('rule_label', rule_label)
    g.add_node('ml_train_or_load', ml_train_or_load)
    g.add_node('ml_predict', ml_predict)
    g.add_node('save_output', save_output)

    return g
