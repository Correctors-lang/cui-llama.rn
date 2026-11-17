#include "models.h"

// Chatterbox speaker encoder: CAMPPlus x-vector on kaldi fbank features, see s3gen/xvector.py

static constexpr float bn_eps = 1e-5f;

// per-channel batchnorm on x [C, T], w/b are null on the affine=False variant
lm_ggml_tensor * mtmd_graph_chatterbox_spkenc::bn1d(const mtmd_chatterbox::bn & n, lm_ggml_tensor * x) {
    lm_ggml_tensor * sd = lm_ggml_sqrt(ctx0, lm_ggml_scale_bias(ctx0, n.var, 1.0f, bn_eps));
    if (!n.w) {
        return lm_ggml_div(ctx0, lm_ggml_sub(ctx0, x, n.mean), sd);
    }
    lm_ggml_tensor * a     = lm_ggml_div(ctx0, n.w, sd);
    lm_ggml_tensor * shift = lm_ggml_sub(ctx0, n.b, lm_ggml_mul(ctx0, n.mean, a));
    return lm_ggml_add(ctx0, lm_ggml_mul(ctx0, x, a), shift);
}

// batchnorm on a conv2d activation [W=T, H=F, C, 1], stats on ne2
static lm_ggml_tensor * cbx_bn2d(lm_ggml_context * ctx0, const mtmd_chatterbox::bn & n, lm_ggml_tensor * x) {
    const int C = (int) x->ne[2];
    lm_ggml_tensor * mean = lm_ggml_reshape_4d(ctx0, n.mean, 1, 1, C, 1);
    lm_ggml_tensor * var  = lm_ggml_reshape_4d(ctx0, n.var,  1, 1, C, 1);
    lm_ggml_tensor * w    = lm_ggml_reshape_4d(ctx0, n.w, 1, 1, C, 1);
    lm_ggml_tensor * b    = lm_ggml_reshape_4d(ctx0, n.b, 1, 1, C, 1);
    lm_ggml_tensor * a     = lm_ggml_div(ctx0, w, lm_ggml_sqrt(ctx0, lm_ggml_scale_bias(ctx0, var, 1.0f, bn_eps)));
    lm_ggml_tensor * shift = lm_ggml_sub(ctx0, b, lm_ggml_mul(ctx0, mean, a));
    return lm_ggml_add(ctx0, lm_ggml_mul(ctx0, x, a), shift);
}

lm_ggml_tensor * mtmd_graph_chatterbox_spkenc::bn2d_relu(const mtmd_chatterbox::bn & n, lm_ggml_tensor * x) {
    return lm_ggml_relu(ctx0, cbx_bn2d(ctx0, n, x));
}

// fcm residual 2d block, stride on the frequency axis only
lm_ggml_tensor * mtmd_graph_chatterbox_spkenc::res2d(const mtmd_chatterbox::spk_res2d & r, lm_ggml_tensor * x,
                                                  int stride) {
    lm_ggml_tensor * cur = lm_ggml_conv_2d(ctx0, r.conv1_w, x, 1, stride, 1, 1, 1, 1);
    cur = bn2d_relu(r.bn1, cur);
    cur = lm_ggml_conv_2d(ctx0, r.conv2_w, cur, 1, 1, 1, 1, 1, 1);
    // bn2 without the relu, applied before the residual add
    cur = cbx_bn2d(ctx0, r.bn2, cur);
    lm_ggml_tensor * res = x;
    if (r.shortcut_w) {
        res = lm_ggml_conv_2d(ctx0, r.shortcut_w, x, 1, stride, 0, 0, 1, 1);
        res = cbx_bn2d(ctx0, r.shortcut_bn, res);
    }
    return lm_ggml_relu(ctx0, lm_ggml_add(ctx0, cur, res));
}

// cam dense tdnn layer: bottleneck then context-gated conv; x [C_in, T] -> [growth, T]
lm_ggml_tensor * mtmd_graph_chatterbox_spkenc::cam_layer(const mtmd_chatterbox::spk_cam_layer & l, lm_ggml_tensor * x,
                                                      int dil, lm_ggml_tensor * segfix) {
    lm_ggml_tensor * h = lm_ggml_relu(ctx0, bn1d(l.nl1_bn, x));
    h = cbx_conv1d(l.linear1_w, nullptr, h, 1, 0, 0);
    h = lm_ggml_relu(ctx0, bn1d(l.nl2_bn, h));

    lm_ggml_tensor * k = l.local_w;
    const int pad = ((int) k->ne[0] - 1) / 2 * dil;
    lm_ggml_tensor * y = cbx_conv1d_dil(k, nullptr, h, pad, dil);

    // context: global mean plus ceil-mode segment means of length 100
    const int T = (int) h->ne[1];
    const int C = (int) h->ne[0];
    const int S = (T + 99) / 100;
    lm_ggml_tensor * ht = lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, h)); // [T, C]
    lm_ggml_tensor * gmean = lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, lm_ggml_mean(ctx0, ht))); // [C, 1]
    lm_ggml_tensor * seg;
    {
        lm_ggml_tensor * padded = ht;
        if (S * 100 != T) {
            lm_ggml_tensor * z = lm_ggml_new_tensor_2d(ctx0, LM_GGML_TYPE_F32, S * 100 - T, C);
            z = lm_ggml_scale(ctx0, z, 0.0f);
            padded = lm_ggml_concat(ctx0, ht, z, 0);
        }
        lm_ggml_tensor * pooled = lm_ggml_pool_1d(ctx0, padded, LM_GGML_OP_POOL_AVG, 100, 100, 0); // [S, C]
        pooled = lm_ggml_mul(ctx0, pooled, segfix);
        lm_ggml_tensor * exp = lm_ggml_interpolate(ctx0, pooled, S * 100, C, 1, 1, LM_GGML_SCALE_MODE_NEAREST);
        exp = lm_ggml_cont(ctx0, lm_ggml_view_2d(ctx0, exp, T, C, exp->nb[1], 0));
        seg = lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, exp));        // [C, T]
    }
    lm_ggml_tensor * context = lm_ggml_add(ctx0, seg, gmean);
    context = cbx_conv1d(l.ctx1_w, l.ctx1_b, context, 1, 0, 0);
    context = lm_ggml_relu(ctx0, context);
    context = cbx_conv1d(l.ctx2_w, l.ctx2_b, context, 1, 0, 0);
    lm_ggml_tensor * m = lm_ggml_sigmoid(ctx0, context);
    return lm_ggml_mul(ctx0, y, m);
}

lm_ggml_cgraph * mtmd_graph_chatterbox_spkenc::build() {
    const auto & c = model.cbx;

    const int T  = img.nx();
    const int T1 = (T - 1) / 2 + 1;
    const int S  = (T1 + 99) / 100;
    lm_ggml_tensor * segfix = lm_ggml_new_tensor_1d(ctx0, LM_GGML_TYPE_F32, S);
    lm_ggml_set_name(segfix, "inp_segfix");
    lm_ggml_set_input(segfix);

    // fbank features [T, 80] from the preprocessor
    lm_ggml_tensor * inp = build_inp_raw(1);

    // fcm 2d front: [W=T, H=F=80, C=1] -> [T, 10, 32] -> [320, T]
    lm_ggml_tensor * x = lm_ggml_reshape_4d(ctx0, inp, T, 80, 1, 1);
    x = lm_ggml_conv_2d(ctx0, c.spk_conv1_w, x, 1, 1, 1, 1, 1, 1);
    x = bn2d_relu(c.spk_bn1, x);
    x = res2d(c.spk_layer1_0, x, 2);
    x = res2d(c.spk_layer1_1, x, 1);
    x = res2d(c.spk_layer2_0, x, 2);
    x = res2d(c.spk_layer2_1, x, 1);
    x = lm_ggml_conv_2d(ctx0, c.spk_conv2_w, x, 1, 2, 1, 1, 1, 1);
    x = bn2d_relu(c.spk_bn2, x);
    x = lm_ggml_reshape_2d(ctx0, x, T, 320);
    x = lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, x));               // [320, T]
    cb(x, "spk_fcm", -1);

    // tdnn k5 stride 2 over time, then the three cam dense blocks
    x = cbx_conv1d(c.spk_tdnn_w, nullptr, x, 2, 2, 2); // [128, T1]
    x = lm_ggml_relu(ctx0, bn1d(c.spk_tdnn_bn, x));
    cb(x, "spk_tdnn", -1);

    static const int block_dil[3] = {1, 2, 2};
    const mtmd_chatterbox::spk_cam_block * blocks[3] = { &c.spk_block1, &c.spk_block2, &c.spk_block3 };
    for (int bi = 1; bi <= 3; bi++) {
        const auto & blk = *blocks[bi - 1];
        for (const auto & l : blk.layers) {
            lm_ggml_tensor * out = cam_layer(l, x, block_dil[bi - 1], segfix);
            x = lm_ggml_concat(ctx0, x, out, 0);
        }
        x = lm_ggml_relu(ctx0, bn1d(blk.transit_bn, x));
        x = cbx_conv1d(blk.transit_w, nullptr, x, 1, 0, 0);
        cb(x, "spk_block", bi);
    }
    x = lm_ggml_relu(ctx0, bn1d(c.spk_out_bn, x)); // [512, T1]

    // statistics pooling: mean and unbiased std over time -> [1024, 1]
    lm_ggml_tensor * xt = lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, x));                 // [T1, 512]
    lm_ggml_tensor * mean = lm_ggml_mean(ctx0, xt);                                    // [1, 512]
    lm_ggml_tensor * m2   = lm_ggml_mean(ctx0, lm_ggml_mul(ctx0, xt, xt));
    lm_ggml_tensor * var  = lm_ggml_sub(ctx0, m2, lm_ggml_mul(ctx0, mean, mean));
    var = lm_ggml_scale(ctx0, var, (float) T1 / (float) (T1 - 1));
    lm_ggml_tensor * sd = lm_ggml_sqrt(ctx0, lm_ggml_relu(ctx0, var));
    lm_ggml_tensor * stats = lm_ggml_concat(ctx0, lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, mean)),
                                            lm_ggml_cont(ctx0, lm_ggml_transpose(ctx0, sd)), 0); // [1024, 1]
    cb(stats, "spk_stats_pool", -1);

    // the x-vector stays raw, the gen graph normalizes it
    lm_ggml_tensor * dw = lm_ggml_reshape_2d(ctx0, c.spk_dense_w, 1024, 192);
    lm_ggml_tensor * emb = lm_ggml_mul_mat(ctx0, dw, stats);                           // [192, 1]
    emb = bn1d(c.spk_dense_bn, emb);
    emb = lm_ggml_cont(ctx0, lm_ggml_reshape_1d(ctx0, emb, 192));
    cb(emb, "spk_embd", -1);
    lm_ggml_set_name(emb, "out_xvec");
    lm_ggml_set_output(emb);
    lm_ggml_build_forward_expand(gf, emb);
    return gf;
}
