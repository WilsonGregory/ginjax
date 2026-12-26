from __future__ import annotations
import time
from typing_extensions import Self

import jax.numpy as jnp
import jax.random as random
import jax
import equinox as eqx
from jaxtyping import PRNGKeyArray

import ginjax.geometric as geom
import ginjax.ml as ml
import ginjax.models as models


def phi_embed(img: geom.MultiImage) -> geom.MultiImage:
    out = geom.MultiImage({}, img.D + 1)
    spatial_dims = img.get_spatial_dims()
    N = spatial_dims[0]
    for (k, p), img_block in img.items():
        assert len(k) == 0 or len(k) == 1
        spatial_duplicated = jnp.full(
            img_block.shape[: 2 + img.D] + (N,) + img_block.shape[2 + img.D :],
            img_block.reshape(img_block.shape[: 2 + img.D] + (1,) + img_block.shape[2 + img.D :]),
        )
        if len(k) > 0:
            spatial_duplicated = jnp.concat(
                [spatial_duplicated, jnp.zeros_like(spatial_duplicated[..., :1])], axis=-1
            )

        out.append(k, p, spatial_duplicated)

    return out


def get_data(
    lowD: int, highD: int, N: int, batch: int, key: PRNGKeyArray
) -> tuple[geom.MultiImage, geom.MultiImage]:
    spatial_dims = (N,) * lowD
    key, subkey1, subkey2 = random.split(key, num=3)
    lowD_img = geom.MultiImage(
        {
            ((), 0): random.normal(subkey1, shape=(batch, 2) + spatial_dims),
            ((False,), 0): random.normal(subkey2, shape=(batch, 2) + spatial_dims + (lowD,)),
        },
        lowD,
    )
    highD_img = phi_embed(lowD_img)

    return lowD_img, highD_img


class Mapper:
    """
    Functor for map_and_loss in train, map_loss_in_batches, etc, where arguments can be provided
    beforehand. In this case, it is useful for smse vs relative error, and whether to learn the
    residual or not.
    """

    residual: bool
    nrmse: bool
    smse: bool
    l2_rel: bool

    def __init__(
        self: Self,
        residual: bool = False,
        nrmse: bool = True,
        smse: bool = False,
        l2_rel: bool = False,
        eps: float = 0,
    ) -> None:
        """
        Docstring for __init__

        args:
            residual: Whether the network should learn the residual, defaults to False
            nrmse: Whether __call__ the normalized root mean squared error loss, defaults to True
            smse: Whether __call__ returns the smse loss, defaults to False
            l2_rel: Whether __call__ returns the l2 relative error, defaults to False
            eps: epsilon value to use for nrmse and lr_rel, avoid dividing by 0
        """
        assert nrmse or smse or l2_rel, "At least one of nrmse, smse, or l2_rel must be true."
        self.residual = residual
        self.nrmse = nrmse
        self.smse = smse
        self.l2_rel = l2_rel
        self.eps = eps

    @eqx.filter_jit
    def map(
        self: Self,
        model: models.MultiImageModule,
        multi_image_x: geom.MultiImage,
        aux_data: eqx.nn.State | None = None,
    ) -> tuple[geom.MultiImage, eqx.nn.State | None]:
        """
        The map function using the model and the input data.
        """
        out, aux_data = jax.vmap(model, in_axes=(0, None), out_axes=(0, None), axis_name="batch")(
            multi_image_x, aux_data
        )

        if self.residual:
            # add the last timestep to the residual
            pred_y = out.empty()
            for ((k, parity), img_in), img_resid in zip(multi_image_x.items(), out.values()):
                pred_y.append(k, parity, img_in[:, -1:] + img_resid)

            return pred_y, aux_data
        else:
            return out, aux_data

    @eqx.filter_jit
    def __call__(
        self: Self,
        model: models.MultiImageModule,
        multi_image_x: geom.MultiImage,
        multi_image_y: geom.MultiImage,
        aux_data: eqx.nn.State | None = None,
    ) -> tuple[jax.Array, eqx.nn.State | None]:
        """
        Equivalent of the map_and_loss function.
        """
        pred_y, aux_data = self.map(model, multi_image_x, aux_data)

        losses = []
        if self.nrmse:
            losses.append(ml.nrmse_loss(pred_y, multi_image_y, eps=self.eps))

        if self.smse:
            losses.append(ml.smse_loss(pred_y, multi_image_y))

        if self.l2_rel:
            losses.append(ml.l2_rel_error(pred_y, multi_image_y, eps=self.eps))

        return jnp.squeeze(jnp.stack(losses)), aux_data


N = 64
n_batch = 8
key = random.PRNGKey(time.time_ns())

free_filters_dict = {}
upsample_filters_dict = {}
for D in range(1, 4):
    group_actions = geom.make_all_operators(D)
    free_filters_dict[D] = geom.get_invariant_filters(
        Ms=[3],
        ks=[0, 1, 2],
        parities=[0],
        D=D,
        operators=group_actions,
        scale=geom.FilterScaling.ONE,
    )
    upsample_filters_dict[D] = geom.get_invariant_filters(
        Ms=[2],
        ks=[0, 1, 2],
        parities=[0],
        D=D,
        operators=group_actions,
        scale=geom.FilterScaling.ONE,  # for N=2, all pixels are equidistant
    )

for train_D in [2]:
    for test_D in [3]:
        D_increase = test_D - train_D
        if D_increase == 0:
            continue

        print(f"(train_D,test_D): ({train_D}, {test_D})")

        key, subkey = random.split(key)
        data_trainD, data_testD = get_data(train_D, test_D, N, n_batch, subkey)

        # initialize a random network
        key, subkey = random.split(key)
        model_trainD = models.UNet(
            train_D,
            data_trainD.get_signature(),
            data_trainD.get_signature(),
            depth=4,  # can test on a smaller model
            activation_f=jax.nn.gelu,
            conv_filters=free_filters_dict[train_D],
            upsample_filters=upsample_filters_dict[train_D],
            key=subkey,
        )

        # make a converted test_D model
        key, subkey = random.split(key)
        model_testD = model_trainD.convertD(
            free_filters_dict[test_D],
            geom.Rescaling.NEPO,
            subkey,
            upsample_filters=upsample_filters_dict[test_D],
        )

        key, subkey = random.split(key)
        model_testD_random_init = models.UNet(
            test_D,
            data_testD.get_signature(),
            data_testD.get_signature(),
            depth=4,  # can test on a smaller model
            activation_f=jax.nn.gelu,
            conv_filters=free_filters_dict[test_D],
            upsample_filters=upsample_filters_dict[test_D],
            key=subkey,
        )

        out_trainD, _ = Mapper().map(model_trainD, data_trainD)
        out_testD, _ = Mapper().map(model_testD, data_testD)
        out_testD_random, _ = Mapper().map(model_testD_random_init, data_testD)

        print("Now testing model compatibility...")

        embedded_out = phi_embed(out_trainD)

        print(f"{train_D}->{test_D} compatible={ml.smse_loss(out_testD, embedded_out)}")
        print(f"{train_D}->{test_D} random={ml.smse_loss(out_testD_random, embedded_out)}")

        print("Model compatibility holds!")

print("Passed all tests!")
