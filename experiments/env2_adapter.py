"""Read-only checks and accounting for a caller-supplied, already built Env2."""
import numpy as np


def preprocessing(market, *, selected=None):
    """Check all built brokers or just the supplied (split index, broker) pair."""
    assets = list(market.Y_splits[0].columns)
    features = list(dict.fromkeys(field for _, field in market.X_splits[0].columns))
    expected = [(asset, field) for asset in assets for field in features]
    if set(features) != set(market.features) or assets != list(market.tickers):
        raise ValueError("unexpected Env2 assets or features")
    if selected is None:
        splits = zip(market.X_splits, market.Y_splits, market.get_envs(), strict=True)
    else:
        index, env = selected
        splits = [(market.X_splits[index], market.Y_splits[index], env)]
    for x, y, env in splits:
        contracts = [contract.symbol for contract in env.action_space.contracts]
        if list(x.columns) != expected or list(y.columns) != assets or contracts != assets:
            raise ValueError("Env2 asset or feature order mismatch")
        # TradingEnvXY's transformer renames tuple columns x0, x1, ... .
        # Check the actual clipped inputs positionally against the labelled split.
        if (not x.index.equals(y.index) or not x.index.equals(env.X.index)
                or not np.array_equal(np.clip(x.to_numpy(), -market.clip, market.clip),
                                      env.X.to_numpy())):
            raise ValueError("Env2 observation values or dates differ from the labelled split")
    return dict(preprocessed_by="Env2", assets=assets, features=features,
                mean=[float(market.mean[f]) for f in features],
                scale=[float(market.std[f]) + 1e-8 for f in features],
                window=market.window_size, clip=market.clip)


def bind_policy(policy, market, *, selected=None):
    """Env2 applies training statistics before window construction and clipping."""
    metadata = preprocessing(market, selected=selected)
    for key, value in metadata.items():
        if policy.data.get(key) != value:
            raise ValueError(f"Env2 differs from checkpoint: {key}")
    shape = metadata["window"], len(metadata["assets"]) * len(metadata["features"])

    def act(pending, obs, held=None):
        """held: actual pre-decision risky weights, used only by holdings-aware actors."""
        if np.shape(obs) != shape or np.shape(pending) != (len(metadata["assets"]),):
            raise ValueError("unexpected Env2 observation or pending action shape")
        if not policy.holdings_aware:
            held = None
        elif np.shape(held) != (len(metadata["assets"]),):
            raise ValueError("holdings-aware actor needs actual risky weights")
        return policy.preprocessed(pending, np.asarray(obs, dtype=np.float32), held)

    act.policy = policy
    return act


def broker_row(env, submitted, info):
    """Read immediately after step. NLV already reflects the broker's charges."""
    broker = env.broker
    order = env.action_space.contracts
    executed = info["_rebalancing"]
    post = executed.context_post
    holdings = broker.holdings_weights()

    def ordered(mapping):
        return [float(mapping.get(contract, 0.0)) for contract in order]

    return dict(target=np.asarray(submitted).tolist(), executed=ordered(post.weights),
                holdings=ordered(holdings), quantities=ordered(broker.holdings_quantity),
                cash_weight=float(holdings.get(broker.base_currency, 0.0)),
                value=float(broker.net_liquidation_value()), trades=len(executed.trades),
                commissions=sum(float(t.cost_of_commissions) for t in executed.trades),
                spread=sum(float(t.cost_of_spread) for t in executed.trades))


def verify_buy_and_hold(rows):
    """One delayed equal-weight entry, then constant units and zero further trades."""
    if len(rows) < 3 or rows[0]["trades"] or not rows[1]["trades"]:
        raise ValueError("expected a one-step delayed entry followed by a holding period")
    target = rows[0]["target"]
    units = rows[1]["quantities"]
    if not np.allclose(target, 1 / len(units)) or not np.all(np.asarray(units) > 0):
        raise ValueError("expected initial equal allocation across all assets")
    for row in rows[2:]:
        if row["trades"] or row["commissions"] or row["spread"] or row["quantities"] != units:
            raise ValueError("portfolio traded after entry")
