"""Forward existing src entrypoints to the KdV pipeline."""

def _dispatch_kdv_if_requested(args, default_step):
    """Reuse this entrypoint for KdV by forwarding to utils.kdv.run."""
    import shlex
    model = getattr(args, 'Model', None)
    params = getattr(args, 'params_name', None)
    if model != 'kdv' and params != 'kdv':
        return False
    from utils.kdv.run import main as kdv_main
    step = getattr(args, 'KDV_STEP', None) or default_step
    extra = shlex.split(getattr(args, 'KDV_ARGS', '') or '')
    raise SystemExit(kdv_main([step, '--', *extra]))
