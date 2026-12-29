//! Only the files the native loader needs, plus the checkpoint's license.
use crate::params::LIGHTNING_FILE;

pub(super) const Q4: &str = "https://huggingface.co/mlx-community/Qwen-Image-2.1-mflux-q4/resolve/746a58556820933a2df5c75887a2570f1ad200c0";
const LIGHTNING: &str = "https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning/resolve/6b0a1176327c01522a44276c5da67331a025b6fc";

pub(super) struct Asset {
    pub source: &'static str,
    pub path: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

const BASE: &[Asset] = &[
    Asset {
        source: Q4,
        path: "LICENSE",
        size: 7_831,
        sha256: "8dc973f024ff95966bea25866efa443fd16776dcb1001e681e3d467ea572b28d",
    },
    Asset {
        source: Q4,
        path: "processor/tokenizer.json",
        size: 11_422_650,
        sha256: "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    },
    Asset {
        source: Q4,
        path: "text_encoder/model.safetensors.index.json",
        size: 51_332,
        sha256: "6b92f45be542f40de5e297c97ff7b341e985e5c2850b3dd674b1dc97d309ba90",
    },
    Asset {
        source: Q4,
        path: "transformer/model.safetensors.index.json",
        size: 49_743,
        sha256: "10df8a76f5191550910ee383638a14aa55483d7e03b50ba0676455602e06fe6e",
    },
    Asset {
        source: Q4,
        path: "vae/model.safetensors.index.json",
        size: 15_704,
        sha256: "b6755e8ad45dff83500666799fbce77839d606b49c9c0b1ae7dce25c72c566a7",
    },
    Asset {
        source: Q4,
        path: "text_encoder/0.safetensors",
        size: 2_138_739_328,
        sha256: "c1cb30320ce8a482d353dd821f8123f15b773ddb00981580142c1a1434326c9f",
    },
    Asset {
        source: Q4,
        path: "text_encoder/1.safetensors",
        size: 2_119_029_339,
        sha256: "5f611e1d8ac0a245f80a79a03b1bfbe0e0ab4164462b8ed2579d16a225a0d601",
    },
    Asset {
        source: Q4,
        path: "transformer/0.safetensors",
        size: 2_128_887_354,
        sha256: "ce0e8ab688a5cec5111972d7231c7fcc672e10f71602d24825ef375d1a8b8764",
    },
    Asset {
        source: Q4,
        path: "transformer/1.safetensors",
        size: 1_878_195_881,
        sha256: "e13feedb023521119a7d5d01c7f16b8ea66970157df3f6e6716bfbe76007a0ab",
    },
    Asset {
        source: Q4,
        path: "vae/0.safetensors",
        size: 1_323_975_289,
        sha256: "4ef2508826e6a0679ae43160073df9249061237a82e745bfb196c3505f0543f6",
    },
];

const ADAPTER: Asset = Asset {
    source: LIGHTNING,
    path: LIGHTNING_FILE,
    size: 67_144_280,
    sha256: "53c69320d4163da51032f90275074028cb098556039c72b45f8dce9f0f9e34a3",
};

pub(crate) const CAPTION_SOURCE: &str = "https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit/resolve/9c4f5209e57b31f4b9dfba735de3fb983739c9cc";

pub(super) const CAPTION: &[Asset] = &[
    Asset {
        source: CAPTION_SOURCE,
        path: "tokenizer.json",
        size: 11_422_654,
        sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    },
    Asset {
        source: CAPTION_SOURCE,
        path: "model.safetensors",
        size: 1_782_040_921,
        sha256: "4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb",
    },
];

pub(super) fn assets(lightning: bool, caption: bool) -> impl Iterator<Item = &'static Asset> {
    let files = if caption { CAPTION } else { BASE };
    files.iter().chain(lightning.then_some(&ADAPTER))
}
