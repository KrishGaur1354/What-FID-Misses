"""haarq: quantization and physical-plausibility evaluation of text-to-motion generators.

Code of "What FID Misses: Physical Plausibility of Quantized Text-to-Motion Generation on Edge Devices".

Main modules:
    ptq, ptq_calib, brecq, mixed_alloc   weight quantizers and the mixed-precision allocations
    act_quant, half_steps, guidance      simulated activation quantization, half-precision steps, guidance gating
    biomech, skeletons, stats            the physics panel, the two skeletons, paired statistics
    text_quant, text_gptq                quantization of the CLIP text encoder
"""
__version__ = "1.0.0"
