import jacquard as jq
from jacquard.runtime import weights_from_block
from test_moe_layer import check_internal, inputs


def test_layer_descriptors(build_engine, device):
    cached, first = build_engine("synthetic")
    engine = jq.Engine(cached.artifact, device=device.index, num_layers=2)
    blocks = [first, jq.JqMoEBlock.random(first.spec, device, seed=14)]
    for layer, block in enumerate(blocks):
        engine.set_layer(layer, weights_from_block(block, cached.artifact.manifest))
    x, count = inputs(first, 64, device)
    for layer in (1, 0):
        check_internal(engine.forward(layer, x, count), x, blocks[layer], 64)
