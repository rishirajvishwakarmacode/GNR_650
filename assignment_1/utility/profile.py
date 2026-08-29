from utility.model_stats import count_parameters


def _linear(batch_tokens, in_dim, out_dim, bias=True):
    macs = batch_tokens * in_dim * out_dim
    flops = 2 * macs
    if bias:
        flops += batch_tokens * out_dim
    return macs, flops


def _layer_norm_flops(batch_tokens, dim):
    return batch_tokens * dim * 5


def _softmax_flops(batch_tokens, dim):
    return batch_tokens * dim * 5


def _gelu_flops(batch_tokens, dim):
    return batch_tokens * dim * 8


def profile_tokeniser(tokeniser, batch_size):
    N = tokeniser.num_patches
    D = tokeniser.embed_dim
    patch_dim = tokeniser.patch_dim

    macs, flops = _linear(batch_size * N, patch_dim, D, bias=True)
    pos_add = batch_size * (N + 1) * D

    return {"macs": macs, "flops": flops + pos_add}


def profile_attention(attn, batch_size, seq_len):
    D = attn.embed_dim
    D_exp = attn.expansion_factor * D
    Nh = attn.num_heads
    dh = attn.head_dim
    tokens = batch_size * seq_len

    macs_qkv, flops_qkv = 0, 0
    for _ in range(3):
        m, f = _linear(tokens, D, D_exp, bias=True)
        macs_qkv += m
        flops_qkv += f

    qk_macs = batch_size * Nh * seq_len * seq_len * dh
    qk_flops = 2 * qk_macs

    scale_flops = batch_size * Nh * seq_len * seq_len

    softmax_flops = _softmax_flops(batch_size * Nh * seq_len, seq_len)

    av_macs = batch_size * Nh * seq_len * seq_len * dh
    av_flops = 2 * av_macs

    out_macs, out_flops = _linear(tokens, D_exp, D, bias=True)

    total_macs = macs_qkv + qk_macs + av_macs + out_macs
    total_flops = (
        flops_qkv + qk_flops + scale_flops + softmax_flops + av_flops + out_flops
    )
    return {"macs": total_macs, "flops": total_flops}


def profile_mlp(mlp, batch_size, seq_len):
    D = mlp.embed_dim
    D_h = mlp.hidden_dim
    tokens = batch_size * seq_len

    m1, f1 = _linear(tokens, D, D_h, bias=True)
    gelu_f = _gelu_flops(tokens, D_h)
    m2, f2 = _linear(tokens, D_h, D, bias=True)

    return {"macs": m1 + m2, "flops": f1 + gelu_f + f2}


def profile_layer_norm(ln, batch_size, seq_len):
    return {"macs": 0, "flops": _layer_norm_flops(batch_size * seq_len, ln.dim)}


def profile_encoder_block(block, batch_size, seq_len):
    ln1 = profile_layer_norm(block.ln1, batch_size, seq_len)
    attn = profile_attention(block.attn, batch_size, seq_len)
    ln2 = profile_layer_norm(block.ln2, batch_size, seq_len)
    mlp = profile_mlp(block.mlp, batch_size, seq_len)
    residual_flops = 2 * batch_size * seq_len * block.mlp.embed_dim

    macs = ln1["macs"] + attn["macs"] + ln2["macs"] + mlp["macs"]
    flops = (
        ln1["flops"] + attn["flops"] + ln2["flops"] + mlp["flops"] + residual_flops
    )
    return {
        "macs": macs,
        "flops": flops,
        "components": {"ln1": ln1, "attn": attn, "ln2": ln2, "mlp": mlp},
    }


def profile_encoder(encoder, batch_size, seq_len):
    block_profiles = [
        profile_encoder_block(block, batch_size, seq_len) for block in encoder.blocks
    ]
    final_ln = profile_layer_norm(encoder.final_norm, batch_size, seq_len)

    macs = sum(b["macs"] for b in block_profiles) + final_ln["macs"]
    flops = sum(b["flops"] for b in block_profiles) + final_ln["flops"]
    return {
        "macs": macs,
        "flops": flops,
        "num_blocks": len(block_profiles),
        "blocks": block_profiles,
        "final_norm": final_ln,
    }


def profile_head(head, batch_size):
    macs, flops = _linear(batch_size, head.embed_dim, head.num_classes, bias=True)
    return {"macs": macs, "flops": flops}


def profile_model(model, batch_size=1):
    tokeniser_profile = profile_tokeniser(model.tokeniser, batch_size)
    seq_len = model.tokeniser.num_patches + 1
    encoder_profile = profile_encoder(model.encoder, batch_size, seq_len)
    head_profile = profile_head(model.head, batch_size)

    total_macs = (
        tokeniser_profile["macs"] + encoder_profile["macs"] + head_profile["macs"]
    )
    total_flops = (
        tokeniser_profile["flops"] + encoder_profile["flops"] + head_profile["flops"]
    )
    params = count_parameters(model)

    return {
        "batch_size": batch_size,
        "sequence_length": seq_len,
        "parameters": params,
        "macs": total_macs,
        "flops": total_flops,
        "macs_per_sample": total_macs // batch_size,
        "flops_per_sample": total_flops // batch_size,
        "per_module": {
            "tokeniser": tokeniser_profile,
            "encoder": encoder_profile,
            "head": head_profile,
        },
    }


def _format_number(number):
    magnitude = float(number)
    for unit in ("", "K", "M", "G", "T"):
        if abs(magnitude) < 1000:
            return f"{magnitude:.3f}{unit}"
        magnitude /= 1000
    return f"{magnitude:.3f}P"


def format_profile(profile):
    lines = [
        f"batch_size:        {profile['batch_size']}",
        f"sequence_length:   {profile['sequence_length']}",
        f"parameters:        {profile['parameters']:,} ({_format_number(profile['parameters'])})",
        f"MACs (total):      {profile['macs']:,} ({_format_number(profile['macs'])})",
        f"FLOPs (total):     {profile['flops']:,} ({_format_number(profile['flops'])})",
        f"MACs per sample:   {profile['macs_per_sample']:,} ({_format_number(profile['macs_per_sample'])})",
        f"FLOPs per sample:  {profile['flops_per_sample']:,} ({_format_number(profile['flops_per_sample'])})",
        "",
        "per-module (totals):",
        f"  tokeniser: MACs={_format_number(profile['per_module']['tokeniser']['macs'])} "
        f"FLOPs={_format_number(profile['per_module']['tokeniser']['flops'])}",
        f"  encoder:   MACs={_format_number(profile['per_module']['encoder']['macs'])} "
        f"FLOPs={_format_number(profile['per_module']['encoder']['flops'])} "
        f"({profile['per_module']['encoder']['num_blocks']} blocks)",
        f"  head:      MACs={_format_number(profile['per_module']['head']['macs'])} "
        f"FLOPs={_format_number(profile['per_module']['head']['flops'])}",
    ]
    return "\n".join(lines)
