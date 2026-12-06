"""Assemble the six selected manuscript PNGs without changing sealed originals.

Table S2's smoothing figure is re-rendered from saved scalar JSON. Five other
figures are retained or copied byte-for-byte. No production analysis helper is
imported. All new artifacts use exclusive creation; logs, previews, caches and
integrity evidence stay in a fresh diagnostics/publication_figures_final run.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/publication_figures"
DIAGNOSTICS = ROOT / "diagnostics/publication_figures_final"
S2_NAME = "smoothing_sensitivity_comparison_publication.png"
MANIFEST = "publication_figure_manifest.json"
CHECKSUM = "publication_figure_manifest.sha256"
S2_ORIGINAL = "outputs/secondary_analyses/lab_validation_sync_qc/figures/smoothing_sensitivity_comparison_qc.png"
SOURCES = {
    "laboratory": "outputs/secondary_analyses/lab_validation_sync_qc/lab_smoothing_sensitivity_qc.json",
    "students": "outputs/secondary_analyses/smoothing_sensitivity/student_smoothing_sensitivity.json",
    "qc": "outputs/secondary_analyses/lab_validation_sync_qc/qc_exclusion_manifest.json",
}
RECEIPTS = ("outputs/secondary_analyses/lab_validation_sync_qc/verification/sync_qc_verification.json",
            "outputs/validation_extensions/coordinates/v2/finalize_receipt.json",
            "outputs/validation_extensions/uncertainty/artwork_receipt.json")
FILTERS = ("unsmoothed", "savgol_w7_p2", "savgol_w11_p2_locked", "savgol_w15_p2")
CAMERAS = dict(Cam0=-70, Cam1=-45, Cam2=0, Cam3=45, Cam4=70)
MEASURES = ("right_knee", "left_knee", "right_hip", "left_hip", "trunk_inclination", "squat_depth")
OUTCOME_LABELS = ("Right knee", "Left knee", "Right hip proxy", "Left hip proxy", "Trunk inclination", "Squat depth")
RETAINED_HASHES = {
    "lab_paired_camera_errors_publication.png": "1a006d6952e1bfd2b13a7c59c6ac5f0948806b45a2cd8968817ba37f8030607d",
    "student_signed_phase_deviations_publication.png": "b1780e210608494fdf2c2786adddf34e537232764b45359456df0939d466030d",
    "lab_depth_bias_and_range_publication.png": "55acbdaee23824105aa425343738e3b40fac5e840e9762da4ae4c5657c65b9d1",
}
COPIES = {**{n: "outputs/publication_figures/" + n for n in RETAINED_HASHES},
          "lab_coordinate_comparison_publication.png": "outputs/validation_extensions/coordinates/v2/lab_coordinate_comparison_publication.png",
          "lab_uncertainty_holdout_publication.png": "outputs/validation_extensions/uncertainty/lab_uncertainty_holdout_publication.png"}
SPECS = {
    "lab_paired_camera_errors_publication.png": (1833, 1200),
    "student_signed_phase_deviations_publication.png": (1833, 1680),
    "lab_depth_bias_and_range_publication.png": (1755, 1920),
    S2_NAME: (1833, 2280),
    "lab_coordinate_comparison_publication.png": (1833, 2280),
    "lab_uncertainty_holdout_publication.png": (1833, 2280),
}
OWNER = None

# Option A exact historical bindings. Numerical artifacts are never resealed.
OPTION_A_OMISSIONS = {'outputs/secondary_analyses/lab_validation_sync_qc/verification/sync_qc_verification.json': ['8444b0291f259f2011160de82569031629f53ff02b962f8aeffdae770f15876c'],
 'outputs/secondary_analyses/verification/figure_polish_verification.json': ['2741266882fb2b23917a34369e8740f39d0ec6556bed0312cda6c2ab747489e3'],
 'outputs/secondary_analyses/verification/input_manifest.json': ['aa156f61584aa8889698263f4585b3a9b3f5a28272c336f94087214cb371a3fd'],
 'outputs/validation_extensions/coordinates/pilot_pause_verification_receipt.json': ['4aaea5c9eced841e93a87985aecf7e24ceee80bcc4c23ed8524cf98b22b9fc20'],
 'outputs/validation_extensions/coordinates/pilot_report.json': ['500fa2a8481b611ecc11980debe0b1b689417f9a07fd07c0cad3cf3ab38dfcce'],
 'outputs/validation_extensions/coordinates/protocol.json': ['4ac582a7e1f56ebdae62811f5b71315177868e3921a9908420e7f7cd59994496'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject10/Cam0.csv': ['7fcfa6de3d456c1272364e958131cbc8f50beaeae0f7af8f210766cdc9628198'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject10/Cam1.csv': ['e2729f042253e103fc88fab4c4808b72f48a413cd9443f908944a235d8766a16'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject10/Cam2.csv': ['4534193f3ee163742df3e5966ef0cde24ec40fcd224dfade229e4a7a04bdf5f5'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject10/Cam3.csv': ['800a24d63ad8502b13545da84e823115f52aed24860659222c73697b6bd8d4aa'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject10/Cam4.csv': ['5b223d23f4720dbe4a8cda943ea938341bde65c76597f5a4dfb6a60d58017950'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject11/Cam0.csv': ['5afdd8be32c3b4cf1900e582b56c601fb9cceeb8a6d8e6c49c4b827399f9cbbc'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject11/Cam1.csv': ['4df1173c16e56ff1d3b16740f7d65e3fb14e72ab9a705188b5eb9b8aa84b4996'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject11/Cam2.csv': ['7fd4265c25e0d7dbb3c2c7bca775db7282c117af86a52af0a7208b80586fa645'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject11/Cam3.csv': ['d1e1016d068498705017518cbda3ee8948da8247ba052ae93f27d62417a21410'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject11/Cam4.csv': ['1089927ad63ca88646b000996c72f795a59c6a0b3b50a327061e45f8d566d05c'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject2/Cam0.csv': ['3e4e417d797d112e746f112f946a6ea0c4d903e6479e143c867bcabc936dbc07'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject2/Cam1.csv': ['0cf2a106a6b8413e7fc6d8a277a0a593e176f0452962f157227341f6e337415b'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject2/Cam2.csv': ['c5e245e933e71b8b3b7758e1fab856f6f725a687e148161245314912e54be343'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject2/Cam3.csv': ['700f405bfee7b692f39ebb6dcaa63a2c2d352abc2711f0f7c140cc6ba1868fac'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject2/Cam4.csv': ['621baf15d0a7bfa814e9cc926112955d099492fcc5acc9397285404a2bd043e2'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject3/Cam0.csv': ['fc52a210b1e7ec6496f9022878e7400f58f67a25516d24bed8dcd1c86e628c85'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject3/Cam1.csv': ['6c5c252873c313758c62321c33acd168610bca115214ce30c628b8754743ca95'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject3/Cam2.csv': ['ee4946944ab664484973d3e19811a94e2988bb7163a72938f546fb6c59a2053a'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject3/Cam3.csv': ['50b5358562ec694fbb4e7cfe60684ae134c97b8dca5dcc9c59bc51604bc46357'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject3/Cam4.csv': ['fade0449c8d1aed1094420bda669616c6630adde30b9f9a14c4de94f3683d711'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject4/Cam0.csv': ['a5a2a785831a2e5fb32c373ef3f7e59ad9e23d0ce31edc02176f97676b6c272b'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject4/Cam1.csv': ['3af2cd7752f276a829a9db014cc8e10ace2920bddca4af2a5267f4fb3c5135fe'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject4/Cam2.csv': ['e46caa59a0a701f682490e9b2079e87a4f719b37633201bb899260869c0771e9'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject4/Cam3.csv': ['30cfffb409531102773a180c7be5b78ac5ed4cf11f71e8cad2b0cc1ab546a312'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject4/Cam4.csv': ['4b625e4fc0cd36b2235382b8700352dd3156a678c1c194eecbee2f423308904d'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject5/Cam0.csv': ['2830123bd1b3ba8748ee054f1b51bb51b109100809a135a219b85713cd10063a'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject5/Cam1.csv': ['5ea0c0f2ba3c573b9b621f5b3c299c7934d3ded27eda4663bb8e0f355fa91be5'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject5/Cam2.csv': ['af2d9807e693f7e076c4f191f4bdc99a9a7830c5cba3607ee46877a32c6254ed'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject5/Cam3.csv': ['833e1d9ec35311c78709d5f2b066b0ad23804273594f65d55ca712a54b24172a'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject5/Cam4.csv': ['db80364649123dc15d698d0c9ef1d398d6dbb628695def5dfeb17eaa8ea59d13'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject7/Cam0.csv': ['30d8609adaba557bce6d8a7e2677090b7d89ee3d44b06e8f678fa5bcf27dd032'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject7/Cam1.csv': ['d2b140ffeb11bafcd052f0b1e08a51f962f857ef9af454d2faf4e3a7687b35ad'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject7/Cam2.csv': ['cd7c1710aed660bb7599b57d43e986e67cd08cb0f2acc540f7e2661de41f30d7'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject7/Cam3.csv': ['07dcf11580448bb012b49a58cac4adbe811f2cb765df999f118ffafc41a6b3dc'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject7/Cam4.csv': ['fe67a4545c60eb0554417c9b51108aaea95fea18d64cd9c79f57d5c3b081adc3'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject8/Cam0.csv': ['eb79cfc2912bcfa56bce6cd54a508ef952a28dec5e599bf330f3a80f74697bad'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject8/Cam1.csv': ['2645fb0a827d8c75e8b921d5b685ae5b7659cb9beaa15ddba91944971a645704'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject8/Cam2.csv': ['5462c02a71c87ade56c5036589a37a08a526032bac7ab56667b8b3faa39b60ed'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject8/Cam3.csv': ['11644348cc2fb4fd130f250e9a3c045ffeba88222fe6992df487f550db97f8d0'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject8/Cam4.csv': ['ffa0d4cb105779e289e7253c6bfc6fca25639434c4c080f16212c45adb55b09f'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject9/Cam0.csv': ['099bbde17c06ce690bc7262c4de83f2ffc3302b59a7cc4ae44dee010aa62b49c'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject9/Cam1.csv': ['757130b664f9495e5e6a3ab9094d36c1cbcc1b28d8962304a1088cb3908ba65f'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject9/Cam2.csv': ['43094a920a9ec89d14b39be5c3146056c0cb2500ab9d7f0c7094f0ef80adf4fd'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject9/Cam3.csv': ['3c40b2362ce5f239efa5f5309d308102559830465c248573561ff778bce3fd38'],
 'outputs/validation_extensions/coordinates/v2/fresh_image_landmarks/subject9/Cam4.csv': ['7e3c7ec160e67e78d37fe24e20730c1f0f3bd1b4cfacfa96952cf4bb9e8d2668'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject10/Cam0.csv': ['d55c1657cdc7366388adec1647a5b285713eab089f9631756ec0fb04eed8ba39'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject10/Cam1.csv': ['80bf0280d40835e69cc0543f73d7c331968d9cab8f5fcb0f7b7185195f510c28'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject10/Cam2.csv': ['98ab95da5172f122990420a7dcf3daeb060151a7f732b12f71e12902fbb1df09'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject10/Cam3.csv': ['891e4d37f19acfb38e5265b35324ba9a787cb1497a89f76c9dca33d2ce7d5113'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject10/Cam4.csv': ['0e5e3160257c2ab56d1b8c6a5ade0ab6aea3c6f7a2ae98ce0a3128ac32afa7d1'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject11/Cam0.csv': ['17a9a16150d266a5f55e4e3cd2a0980b63e39c7923685463dcc38e20d9d5ed09'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject11/Cam1.csv': ['67fb9f614dc573d4814697032df6f671c2764a46f856c9f10b6c0e2acaf28723'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject11/Cam2.csv': ['488a63d0cb38bb23daef41a9f7b0b26217c407d06f9fc8af58ee7671e8110057'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject11/Cam3.csv': ['a6221e4e95bb33a21d99db724caa3d1fcdc4f5954917de67537dd5f75ac68938'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject11/Cam4.csv': ['155b3cfca1bcd53a6bd89ef451028668a2d2a8604e26863a05cb04a43f1de768'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject2/Cam0.csv': ['404ea3883e905deab442e8d059417f50cc7f0eeb4122c2a8141221aca6b5b55d'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject2/Cam2.csv': ['c0304e9731a5b3566d08b033833b46c2d1929ce0e7fed5bc85046b1581ebfd97'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject3/Cam0.csv': ['3eef56be0df48f3a22aff3a2b5eefc52205f1133e5611563cf31094972072153'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject3/Cam1.csv': ['4fef165dda9e04b081e5a46a83c02c8c28dc8e4ce5f1d862c14dcc3d57c61ff9'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject3/Cam2.csv': ['f6beff1e8edde5d2425dae791c330283fdcc006e0d9419fa20a79213e871c5bc'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject3/Cam3.csv': ['2e7b3c731aa0de7db7c6d68b098debd8ba9f3587f01ae4a455900ad28e881597'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject3/Cam4.csv': ['66ca22029d47b70a07eddae80e55a6a9399ef14726b6bc84e320fbe38614d8f7'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject4/Cam0.csv': ['c2bf53683b5d40e1848d756b3bdbdb3bb04ede31957f27bc77380fc58f4afd8b'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject4/Cam1.csv': ['3d9c9ad631db305187a148206995f53d1bc0a493747482b1a5a2995ba3176882'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject4/Cam2.csv': ['0988925e3d3f9e1926ae147e3c5a185c4e698e4670dc9ed962f65e4981b228bb'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject4/Cam3.csv': ['3f642f4bd73fd05f43b69d3944ceb76982c042a9e29194b069756a97bf9213f6'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject4/Cam4.csv': ['08fec100a1bf262fa3ee6ff4e3de6d5c3c5bcba5723aecb637028a792f8c8d1c'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject5/Cam0.csv': ['8f625b8c73471bd28d55bc15dabb697583eecb7a70702d107c2c18004fde3ae1'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject5/Cam1.csv': ['55b227cac1e42ccd3c59e43bf2d9139b03944e07f7f4fa0a476f8f5ceb74b6ef'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject5/Cam2.csv': ['ce1a672c312e8e8d0da541c85ca44eaede8a30c6b3bc1ad5e6e61b24fa69cfbe'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject5/Cam3.csv': ['80abbc70ee987df189718bf8ec87d8db2735ef55fb03de8f8ae568ce87de7060'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject5/Cam4.csv': ['5d4a10d42ba8ceec9d2cc1af474fa208a29234377bf4a1a46025cbc8b386e3c2'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject7/Cam0.csv': ['8c888d07bfdb6960f9102b044721e4db867c4c1ad352f0101ce66c416bd44313'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject7/Cam1.csv': ['3266d091b70510c143027f97c47234f5de83bb598ab7902aee5f347f8af3ddeb'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject7/Cam2.csv': ['c5f5bfd6ef2744659642dc56be0a6da8535b798c16742918759bce2d3f81ceb2'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject7/Cam3.csv': ['1f2b8a430e9bbe67c3bda4fc72ce5b683bd910471ae15c1f076521c100dd4eb2'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject7/Cam4.csv': ['6cc30af4be67b997f5e4363723647e21b05d4378c5d970c9680d82049cd562cb'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject8/Cam0.csv': ['01b29eb643421b1029b5cb51b2f0b4839fa0aaebfc85fd89056f12d8932a3cc6'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject8/Cam1.csv': ['df0060cb811106c6e3be983672ce9d9960a771adb7cdb6ea56d51d23b82f1f9f'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject8/Cam2.csv': ['526bb5cc28b034471837b50aec024c7ccabd324b4ee38a999365cb1f315cc39b'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject8/Cam3.csv': ['46f05281f3ecf3938bcf148e25f21389514f6cc2666473ab00d223af7e0d1efa'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject8/Cam4.csv': ['1c47aacd4739ed50409503f624875db4ad3853ec66a2b4108ce58ac7822f4bcf'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject9/Cam0.csv': ['4f8699fd6cc5914f4c60099171ec960696b000cc96456d3aa9b83080a5914225'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject9/Cam1.csv': ['406d106b9810ce95de62e6d89c03e9cc922ddda953e16cfdf79e4fa740f0082c'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject9/Cam2.csv': ['800590019379477841d602cc66a62ed08d1b394ac2d0f9ba1bed2b49260f895f'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject9/Cam3.csv': ['a003d77de719ccc7b4565e7510b8a1fbf6bffd606147e5b6460fe572c9076623'],
 'outputs/validation_extensions/coordinates/v2/method1_scoring/subject9/Cam4.csv': ['481066f7af43d8875ed44343d49082e5f35e3b848672a4026f8238bb56650169'],
 'outputs/validation_extensions/coordinates/v2/phase_repetition_errors.csv': ['bf2d878879992f0571cc672450e86629366d85f3450fe8b5a536fe0cc40e0a23'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject10/Cam0/pose_world_landmarks_smoothed.csv': ['4b755e6174c1873f1496f05949009fa580c02d82dbc0c6bf4c75b2f39195908c'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject10/Cam1/pose_world_landmarks_smoothed.csv': ['913e7e0bc4bce1e150187e45387ea6145d25a7eff85742dc9a91d0cb7e144efc'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject10/Cam2/pose_world_landmarks_smoothed.csv': ['a342e0bd00a2f6cd6eb8e5e1b52cc2d0c3ac9b10d8c52bc327c5194f26feff5a'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject10/Cam3/pose_world_landmarks_smoothed.csv': ['d3a9331669da2d1de4f613aa0566ecfbf700c5b402f151131a81e23668b23a4d'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject10/Cam4/pose_world_landmarks_smoothed.csv': ['60308b1d5d365b419feb98c65a1a6341e827bd91f344dbb046ee0192867e05eb'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject11/Cam0/pose_world_landmarks_smoothed.csv': ['b9bf954bbe0e80231932a2b00ba80819c52e944e2f71d9c33c55c538589f7c9a'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject11/Cam1/pose_world_landmarks_smoothed.csv': ['6297eb8cc45f2eee5dbe1bd95c2742a7e93af3ca5e3273b7d17bb98f23866117'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject11/Cam2/pose_world_landmarks_smoothed.csv': ['6f9f68cda11c350a2751bf7fb0d0da6640b1145001f114f2c5e34c1ee16716e1'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject11/Cam3/pose_world_landmarks_smoothed.csv': ['2a790ddbdc17a07323cef2552f4560a7cb9937cebe0af641ba4b5ca3e13c2d08'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject11/Cam4/pose_world_landmarks_smoothed.csv': ['2f0893171789d9d204baada5559ee40185d6894c8af23e92e901907bef3992b3'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject2/Cam0/pose_world_landmarks_smoothed.csv': ['15357c74a1096b7d98dc9f6ace8391206e15eca23c58614790e888344ab8809e'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject2/Cam1/pose_world_landmarks_smoothed.csv': ['53cbc976a0647602d73acbdcc3d4951d92bb86194b90f4c3c886cdc38c74bc51'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject2/Cam2/pose_world_landmarks_smoothed.csv': ['5898d3f40ca3173bfca15bf525c2a2101c9029949bfc8968fd1192831c821a5b'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject2/Cam3/pose_world_landmarks_smoothed.csv': ['641dc787704dda78e4d8859ad966c6a1d2747f9b79e445728e30f3204bb3edf6'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject2/Cam4/pose_world_landmarks_smoothed.csv': ['1c3b72daf76aa403c26da4c669a93f5c1d0f8e154925fadd78809c33f312f377'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject3/Cam0/pose_world_landmarks_smoothed.csv': ['93ef84e65c9277f69929c56d1799632bb33ec9b5d09f6916823d8ce110ff8c38'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject3/Cam1/pose_world_landmarks_smoothed.csv': ['120f50951a3d128297a3008bdc3be9e982ec8359575f202be29805f755685214'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject3/Cam2/pose_world_landmarks_smoothed.csv': ['3a87e2a65b9dfac4eb954418e5d266e729209e03e2a3bd933d9af93a258bdf03'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject3/Cam3/pose_world_landmarks_smoothed.csv': ['55de8181ccb0263e24f93ad21f93ce22cbe55ba2557ae84423599eb029d5b40f'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject3/Cam4/pose_world_landmarks_smoothed.csv': ['94a1aca3257ec97940a8fcf85e1467221c08508de0cda9483dc529f10e2415b7'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject4/Cam0/pose_world_landmarks_smoothed.csv': ['f66ae18c6be2de9435c7e969079ef651fa8bdffdca3a295ebd282e349ec8b3c5'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject4/Cam1/pose_world_landmarks_smoothed.csv': ['2762bb9722b93ab57e2ea9526c8a75c0f36b5e7d88432f764111ffef5cd34bff'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject4/Cam2/pose_world_landmarks_smoothed.csv': ['b7e515383174a7eab6b1f6b476a3a32c202b135acba9b12d3c409f333bb8e805'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject4/Cam3/pose_world_landmarks_smoothed.csv': ['09d085bbc09d9cf085e90b92b7c397a30870fe09c4c38a0de12c30b3bc3e8367'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject4/Cam4/pose_world_landmarks_smoothed.csv': ['18f6e6e7c4b2f6cd559d08c612c519171f4e65e0c6c070876c1342cdc8e18252'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject5/Cam0/pose_world_landmarks_smoothed.csv': ['6281f47432b7fa626e2b268bb1ff6d358f16a95f62e5ecff60f1e2069c315cb6'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject5/Cam1/pose_world_landmarks_smoothed.csv': ['87729e2b8a48dca2eb3bc037a88d0563721187fe37e96681d795b306bb7677ea'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject5/Cam2/pose_world_landmarks_smoothed.csv': ['b8baf0c3f6c4ffddfa0f69ce04493c37ced579891910cc9500f29575daddeac0'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject5/Cam3/pose_world_landmarks_smoothed.csv': ['ab2f5b772322f4cec8ec3ff4d7a9faf4b932175c3fbad19b17c0c73699eb5b79'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject5/Cam4/pose_world_landmarks_smoothed.csv': ['741409215a34544b48dd5d84d4088961be80968e6e6e0cd3138672f314f9b997'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject7/Cam0/pose_world_landmarks_smoothed.csv': ['f2ce452af0a74d3e309c1fe5f47dadae6237b4bdb87f901975f60d85e9076151'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject7/Cam1/pose_world_landmarks_smoothed.csv': ['53864362c44eb4b49ac37e0ef7870098f4430eaa40a040f1f40222110524eaf0'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject7/Cam2/pose_world_landmarks_smoothed.csv': ['eea5f4783002a1eb66fa8349c9af5cee8f12d08581fd02d6b95075d3f7f3d41b'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject7/Cam3/pose_world_landmarks_smoothed.csv': ['5bb24bf07df992f733471681f01de0e3c0c24ebc946316be24e936473915e52e'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject7/Cam4/pose_world_landmarks_smoothed.csv': ['5b6a325f80da132867cdf5a1ff3a2a2b79b5b753c49dda9867be3ffabce3d849'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject8/Cam0/pose_world_landmarks_smoothed.csv': ['5d23518fe9b94b44c67620fbdd3c1363990ca601d11f43c383c24d47a2b49cb3'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject8/Cam1/pose_world_landmarks_smoothed.csv': ['2e2d18b6585070a996cdaea96d179c59741492738ee440fd51dcf0745663ed2c'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject8/Cam2/pose_world_landmarks_smoothed.csv': ['25298f18e213235a4a23c660b53e7884e8864ef9a9e325bc66e6ad12a52d0ae1'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject8/Cam3/pose_world_landmarks_smoothed.csv': ['e67ffbdf5b0d20744a544c681100a75482aca94e28cbd0d89369b2b715e201fc'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject8/Cam4/pose_world_landmarks_smoothed.csv': ['8ff8199e979675dd2b5ed0af1d4a7bf40a33fc64eaa51d463062c713acbdd970'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject9/Cam0/pose_world_landmarks_smoothed.csv': ['1674ae0184d221c6be5d7764efdfa8a2b2c12c9b1e5fe08f270d13c7e95eac84'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject9/Cam1/pose_world_landmarks_smoothed.csv': ['ca29178ba90dc9485d0eed6438969865a99bb201a491c3ab33e97333194e2ee8'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject9/Cam2/pose_world_landmarks_smoothed.csv': ['f4b1437b9038b008c1966df7a26f31aa520169c6dc9eb14ddd091e9d9b5ed693'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject9/Cam3/pose_world_landmarks_smoothed.csv': ['f718371a5f4b9b1de1a8b802f307f48b1ef8f6027edb391b82a93e55dc9a65ad'],
 'outputs/validation_extensions/coordinates/v2/world_landmarks/subject9/Cam4/pose_world_landmarks_smoothed.csv': ['f372bf412f6e34e7fdf108270fdda8b9745e7785092fe5e9f456835c5def1d7a'],
 'outputs/validation_extensions/coordinates/verification_amendment.json': ['7824f1198c544d3f9f9ba81864d877e6a099ecc0450974d7576d9956e1c4a672'],
 'outputs/validation_extensions/coordinates/verification_amendment.sha256': ['4d3df474fc7cce66e8e6510208e47342e4bb7d2086b9b4845908e84e848d0a11'],
 'outputs/validation_extensions/timing/pilot_boundary_diagnostics.json': ['8a85df4d518a41442b31f8ae04efb5ba8ecec45e553bfceebe4e4825723ab548'],
 'outputs/validation_extensions/timing/pilot_subject2.json': ['cfc43668d40a63fd17988691e84d46f0916fff6f75b274f9ed5e86b7464f8141'],
 'outputs/validation_extensions/timing/pilot_subject2_reviewed.json': ['2235efaeaed21ba2696b504530a7cf28f90e884350cb32c74a7ff9b21c537242'],
 'outputs/validation_extensions/timing/protocol.json': ['ae773d60c15b514fd050be30ee5d17619e845e75a97070ea2302eefd721042ed'],
 'outputs/validation_extensions/timing/v2/audit_45.json': ['d3339ce903e0fd02207661a4ff5e7b1437c18f7bc32f41587943cab6fabdb974'],
 'outputs/validation_extensions/timing/v2/finalize_checksums.json': ['4092c012a23e4678a04ea591364360e514c3cbc54a5d3fa39949eb8392069f9f'],
 'outputs/validation_extensions/timing/v2/protocol.json': ['f14f88503c655210f6c01b1949b924aef2e2de8360f357f891d96aff32083cad'],
 'outputs/validation_extensions/timing/v2/protocol_checksums.json': ['8fbe95de125787c748f6e047df1bd8d1d5ca98358181f035bfa9b386c92a8cbf'],
 'outputs/validation_extensions/timing/v2/timing_handoff.json': ['bdd17fe67c46903dcd4b2da3067783e26d17fb70c05a41a338f43db00f6b5fa6'],
 'outputs/validation_extensions/timing/v2/timing_handoff.sha256': ['744b4b578ed77e7735f66cb025a052d968e63e9072823b2585f49d6a21d84d36'],
 'outputs/validation_extensions/uncertainty/workspace_integrity.json': ['828ff1d89edbce4604ea22848ac20f9e0b656994f4704b305011b5e82eca5f55']}
HISTORICAL_IMPLEMENTATIONS = {'tools/secondary_analysis/analyze_field_table4_table5_ci.py': ['d2418ce6a7fab9d9a6d09a8bad6e5065c9bee79f6d194cd422bfc0ef1bb9c676'],
 'tools/secondary_analysis/analyze_lab_coordinates.py': ['c82100fc1484448ddb660109112db3ba81ac14f06179078e92f44b6ec8a41175',
                                                         'bc2d096e0208541c83c321e68032eb73d04d218b460d502fefdeabbbfa75b304'],
 'tools/secondary_analysis/analyze_lab_timing.py': ['021ec291b4f4900d20adf12fe7a16b7109b27c4fcb930a6c80a5b8cb28a47918',
                                                    '4c1214305033ac1283b1b4ef05a5a0319165d5fe638c608131830e7ba98ab8e6'],
 'tools/secondary_analysis/analyze_uncertainty_holdout.py': ['8dd30e81dc7c778f78cec3249661525f1bed83b6774ccc268a3fd00c0d73174d'],
 'tools/secondary_analysis/assemble_publication_figures.py': ['5e1a400346bf284a0b6937c6ee5cc0e711a81f85448a6c8ab47c93d1455f4d41'],
 'tools/secondary_analysis/export_publication_figures.py': ['a9bfea4d333d3c30ace1aae198286d763be9b4ed8f4a055d1bf196ceebda2d67'],
 'tools/secondary_analysis/test_field_table4_table5_ci.py': ['4ff46d103eecea78a9a592155a1e443a8a74398cad1d1afc23ae0d867808f9cb'],
 'tools/secondary_analysis/test_lab_coordinates.py': ['e283a5cc31e22f9138b7690e55c2179a38e40598f88a830431502e8aa3b515a3',
                                                      '9bec1f57afe116c5c777db7f64c4406086b22cf6b6dfb940750ef03235230f98',
                                                      '78fb26b856e0816413d16ae53aeadd7e51454bce029a54c22ff089d8326e8cc1'],
 'tools/secondary_analysis/test_lab_timing.py': ['6a71bb86c899127958561dcd121811bbf74b0c89574a32bf705b54fd47bc8251',
                                                 '55b22de372ef3b5114b7d025f6180122985d62903d05f06ec7083243a1228c20'],
 'tools/secondary_analysis/test_publication_figure_assembly.py': ['8265953fe52cdf330a7d9f8a1dc8f0ddb3111c8d182e68d90824847016b96410'],
 'tools/secondary_analysis/test_publication_figures.py': ['2ae9a62154f0a2793bf43d599fcd69ed0a3e6a9f88004e16bcc92a6f2fd2b841'],
 'tools/secondary_analysis/test_uncertainty_holdout.py': ['97be937b4d5360a1330ff6c4096d9037a06fb302406d781398e5458adfec3cd4']}
CANONICAL_STUDENT_REPORTS = {'outputs/statistical_analysis/participant1/repeatability.json': {'canonical_sha256': 'f6f28ebcd29f7adbe67eb191abf6ddd2f8e0a7ebb96eec7371e458566ce6eb72',
                                                                  'historical_sha256': '3a8761d67591918684bb462e70180039e9037804af8a1b9dcb3c89d9e368bb96'},
 'outputs/statistical_analysis/participant1/robustness.json': {'canonical_sha256': '008937015254617198ad7571c4491a8d22adfcd53860e391bfb7d62871244466',
                                                               'historical_sha256': '4fa2920d378a172bd455339f37884ec10e80294d58851afc08add90d9b267038'},
 'outputs/statistical_analysis/participant10/repeatability.json': {'canonical_sha256': '3c55516e4fcc2e077e5fcaac4f9ed915b49e8065931c54fc75da26787ba27ef3',
                                                                   'historical_sha256': '86fc2dcb6345050a38bd3a0e24f82fcbfd1e6496a23e53126142e4bf6957e56d'},
 'outputs/statistical_analysis/participant10/robustness.json': {'canonical_sha256': '47c131a943aa22562a6a151cd9e8b153f05e801b8b2c67c133b7732877e34e10',
                                                                'historical_sha256': 'ff9cabed7866e1146fe1b09f0262bef4f39ea775689289ee17ed0330c1717a42'},
 'outputs/statistical_analysis/participant11/repeatability.json': {'canonical_sha256': '9335036e775f001131c088ba187535e1565d91cb9ff100c08c7a4e5a93a64b94',
                                                                   'historical_sha256': '7209216378c67054c538f009bba917434ec10fef583f994726b12919885d3097'},
 'outputs/statistical_analysis/participant11/robustness.json': {'canonical_sha256': '9e9c06cff15272212f716a31e90db7dafc7f57a9d63d735b7f3b91c1b379d746',
                                                                'historical_sha256': 'be98381919fee5e4dcdb244247508c75836b8f44489c4e0cd6721c1c34bc52e5'},
 'outputs/statistical_analysis/participant12/repeatability.json': {'canonical_sha256': '5b4a705ccf09524a2325ad569b1c6a6826b893a4b665665898d8f752aaf40b5b',
                                                                   'historical_sha256': 'd363151ba8a7b40dae6f53f5d1a2e6b3fd3f28feb08cf7ea262d93fc7b92b580'},
 'outputs/statistical_analysis/participant12/robustness.json': {'canonical_sha256': 'a49b2ae7648c5ae091870cb09f848a66575f46c30587be300da2cb9055df88f4',
                                                                'historical_sha256': '2a43ae453e9d27ff3c4d749ebca2c1139967ac8e029f546baf91e0665e84baea'},
 'outputs/statistical_analysis/participant13/repeatability.json': {'canonical_sha256': '97aa347b30637878d1c30559f7d0adfb1320d2b73c59639d1a723fced0f9f9d7',
                                                                   'historical_sha256': 'd0deb7f5b6b37dea9d2a82a0cd8e1ce7fb4ed83c602884f8a063d918bb9376dc'},
 'outputs/statistical_analysis/participant13/robustness.json': {'canonical_sha256': '658323c87fb2e3911634d8a6c805a9618d9dcd7228c10aeab563a46d685532c0',
                                                                'historical_sha256': 'a696490c8a325c956dbb77c7cf297e663a4be2acfea67d01c9d372590fe81e8e'},
 'outputs/statistical_analysis/participant14/repeatability.json': {'canonical_sha256': 'fee081af41520b704bd53f8597e3f25c027ac93d57598635f81244648916b648',
                                                                   'historical_sha256': '70216a07cff25f0b5f35c2acbedf76225febcbb7804b93003e3dbee4b9f236d6'},
 'outputs/statistical_analysis/participant14/robustness.json': {'canonical_sha256': '78833208009ff037317ce5551a07706ff92b78099f475970e143e0a06ad8084a',
                                                                'historical_sha256': '3b56fd15e9536a257fdce5fb6c88f4b717e2ee3071271a613d196a16ab568470'},
 'outputs/statistical_analysis/participant15/repeatability.json': {'canonical_sha256': 'ee869a6f86a615b73eaaa6cd14fc1ba6599658408b13eab9871cb9e1df8c2b0a',
                                                                   'historical_sha256': '77226e62eed39d5a4ed99891a11114f8ab313e41b5c40f832d04a3c869361fb7'},
 'outputs/statistical_analysis/participant15/robustness.json': {'canonical_sha256': '74045e2ddd85731bafdc94b154de0620f36b0adc5b70a3e3bf3837db2cf0dbfa',
                                                                'historical_sha256': '31d35409b8264b314ad05e12f9e9207b7b28c4d6b1d79c74adf62087f41da8b0'},
 'outputs/statistical_analysis/participant16/repeatability.json': {'canonical_sha256': '36175c51261e6bc5628b3b06c40bdd7f176afeccc9e0ae165e6bcb381a4eddd7',
                                                                   'historical_sha256': 'c9ccf3fc3682c2414f5777c00d6093b2ccc5d57eba854d0f65402d9ed0f22638'},
 'outputs/statistical_analysis/participant16/robustness.json': {'canonical_sha256': '1228cb94bbca4a6a1061373a3da8efd970db174b8ce8e9bbda6c9513b01ed49d',
                                                                'historical_sha256': '0fe756a0aae14266a02e94a3d0cd80d87fbcb80c79542fe8063b68280efa73dd'},
 'outputs/statistical_analysis/participant17/repeatability.json': {'canonical_sha256': '6ee01d4012e990bace111615d7864a7e8003b3baad9101133a5fca4f153d769f',
                                                                   'historical_sha256': '5baad3ca54795c24ea74d67d7c3304ca0260e9dde9f62d90435570a94ec46611'},
 'outputs/statistical_analysis/participant17/robustness.json': {'canonical_sha256': '12901f896f5fafa7eccb3d2b7101adc59c6b1de6fc1c7da363bc27feab61e02d',
                                                                'historical_sha256': 'b2d98a86e194a4e3cf11aa3fa72178c85b42c87f62a6f7fcfc37890db68bc7a0'},
 'outputs/statistical_analysis/participant18/repeatability.json': {'canonical_sha256': '986a00c92eacdac504d6fd3d7ac58a2d0012f8153b785e27c22940b0114984be',
                                                                   'historical_sha256': '9bfbc645ee40ccbb0ce35acbf48f27381645e7123fae43daac7d5e9c8ea687b4'},
 'outputs/statistical_analysis/participant18/robustness.json': {'canonical_sha256': '21753a8f2ac2ba78958194ca906614d37f81044befcde3cf1c7ac9d872da17e3',
                                                                'historical_sha256': '28d26823f4426cf919e3f9f8c41342ca9caee1df4328183b8eb1ad80d868a900'},
 'outputs/statistical_analysis/participant19/repeatability.json': {'canonical_sha256': 'fcdb10d568a723597045778a35debdafb36a1b2dc5d06eb555ff9d7fd325fc0f',
                                                                   'historical_sha256': '4310ce8675c1c935da4b83cf06b6897dc3547b9b4bae55e6be84ef5031537b11'},
 'outputs/statistical_analysis/participant19/robustness.json': {'canonical_sha256': '3307be7660b9ca67e503650128b4eb2012e55988653796cbc98cc8a6f67065a9',
                                                                'historical_sha256': '6e4b5b26b74e57fed0f1bc0564fa6b57ab54b49e13968fea3cd951c3b9cd4d57'},
 'outputs/statistical_analysis/participant2/repeatability.json': {'canonical_sha256': 'e54ceb3df8b62153135e7054487e64ca29038b9f4c42111ba283c76284854c41',
                                                                  'historical_sha256': '18e43904d94653517433a7182177dc752a686d34626b07de28b7221168f75b8b'},
 'outputs/statistical_analysis/participant2/robustness.json': {'canonical_sha256': '7636fe2c0191c1e745c2c0876f7576110a0abe3e522d99394ea844e723efb7fe',
                                                               'historical_sha256': 'c04ef03bd1c7a96f6d68d6d238cd0e696c7a53ce456f8cb3a1b659818bea496d'},
 'outputs/statistical_analysis/participant20/repeatability.json': {'canonical_sha256': 'c5e06dc666513aa2688dc850a19b697cfefa69051ee4039ad1651ab674a696db',
                                                                   'historical_sha256': '9e5ecd51d6b69271f393db7fcad077bdcffb77c7bd412a9072ff4e566fd98747'},
 'outputs/statistical_analysis/participant20/robustness.json': {'canonical_sha256': 'd5fe0a943f31c13912f0c1a12851e9ad268777be48db4ccd8d5b5c41200dd181',
                                                                'historical_sha256': 'd8d1956dffca873298e8b870aceb5c555ca6d35f4e6ac3a7718b6763dbb8a6a2'},
 'outputs/statistical_analysis/participant21/repeatability.json': {'canonical_sha256': '6313e0f92cd7f7dea90312f551cedd8d0914257896d8d752f1f89e27700a723a',
                                                                   'historical_sha256': '319fa5aa521c8a5dcdcf34a62595613035df42d623ec82d2e83296afa88715d7'},
 'outputs/statistical_analysis/participant21/robustness.json': {'canonical_sha256': '195f4e6cf83f1ac5dfb62dd52a003ab295df7be6253a6efed64fb1d0acc335d3',
                                                                'historical_sha256': 'a72580361aa4079af1173554e7f5de8281034ef2f621d209416e80b3b27276e4'},
 'outputs/statistical_analysis/participant3/repeatability.json': {'canonical_sha256': 'b97d80ad812c2efbf74673ff7e871e5cea8eb9986602621da30435234e78938f',
                                                                  'historical_sha256': '3b5423265bba430c3d47129a3cffe1faf35ea6820fbca895b00e21e7f6f82d96'},
 'outputs/statistical_analysis/participant3/robustness.json': {'canonical_sha256': '1d6edb6127a27bf9161b6e6cb4e3955ca796471e7fa799ee2e9aeee6d2293e1b',
                                                               'historical_sha256': '570c5ed8a8dba3ce434df508a3c11c1ea2a17e868d1d9cc0d428391baa884d74'},
 'outputs/statistical_analysis/participant4/repeatability.json': {'canonical_sha256': '39b02eb4aaefd4d7c095c005ca9b27849f62a93ffbe9a1a7f929113639d17d42',
                                                                  'historical_sha256': '916f3357377a6b8ccce61f74a89410841cdb05c1cfd37eea5b7de86e4517f0f1'},
 'outputs/statistical_analysis/participant4/robustness.json': {'canonical_sha256': '0032053558fc4edc4ce2a14cbbbec4df7cf1567aedc884e1c99b74a2bfbde77d',
                                                               'historical_sha256': 'c542fb97c746495f176e865e2f72892f3668edea7b2b7269b8a29a64a3f83ae0'},
 'outputs/statistical_analysis/participant5/repeatability.json': {'canonical_sha256': 'e44613eda904b7e24a01ea912e3823022e3fd861dec30b920183e3ac15c474aa',
                                                                  'historical_sha256': '55e15b4b465aedf51b58f23fec211156e7dcec1ea79d62e7aa5825d21d41a906'},
 'outputs/statistical_analysis/participant5/robustness.json': {'canonical_sha256': '7f0a9f5a18a0bf7e985113d9197c23cd40ef4d280fc1a568b081c640c1528921',
                                                               'historical_sha256': '902bab343c12b9e161187f5c6d7aa4d12d6aa25e216006e5c8541e6b668f7dc2'},
 'outputs/statistical_analysis/participant6/repeatability.json': {'canonical_sha256': '6da4ab96ecdf8ae31da490c8dadca763f5944cab00f0032bea26dbb695191280',
                                                                  'historical_sha256': '11371b5dcc5eec2bccd08a0cd41fa96cc698eed601f0d33e63dd78b1d5aff9ea'},
 'outputs/statistical_analysis/participant6/robustness.json': {'canonical_sha256': '23ca3f7d5330b97e4fb3df617b25aa70198975bf3f1cf67fb98e0d8c0a90f43f',
                                                               'historical_sha256': '034f9d3c1d7371ed9a52e000e9c7a195282c77ea5d8513ac441746adc9dac651'},
 'outputs/statistical_analysis/participant7/repeatability.json': {'canonical_sha256': 'b4bf9a6429a739a13d907ebb9af386f4cf2eca0d6337c63a507973f148fbdf26',
                                                                  'historical_sha256': 'e009fa58517012f903e0186fd41dfca15fb1da35b55f267aaf47cbb78ba1faf0'},
 'outputs/statistical_analysis/participant7/robustness.json': {'canonical_sha256': '0ac88023c3500672f703dc2efd06fb59cf4bc8ace0163245966124b52694fc66',
                                                               'historical_sha256': '8cae77f6ef49bd5b067070d050f2d74e26262fba1172a23dc248d11b8450636c'},
 'outputs/statistical_analysis/participant8/repeatability.json': {'canonical_sha256': 'b06619cd8b80251a9760f3fde7d952b530b33f3d999366ef15be2e0111105f4a',
                                                                  'historical_sha256': 'aa14ccaaf9376f98802acc58ad17d163f0b5770e3014533f9d8e880fd0b604c0'},
 'outputs/statistical_analysis/participant8/robustness.json': {'canonical_sha256': 'c548f18ba04bdc83a515b7f6797ba5fa37549142dddc8c7208f2685479f10227',
                                                               'historical_sha256': '4d6827e17505c39bb77f0309429c8c067e900266f628d4dfc004e2af7ed0a9f6'},
 'outputs/statistical_analysis/participant9/repeatability.json': {'canonical_sha256': '80a34ccdaec816ae9bf1dbb62ab7f2557588656fa0842be2015798d564c338f9',
                                                                  'historical_sha256': 'c60b6813814f4bc69a7254349266cf3817dcd84d3545e9b2be051ec827ef23f4'},
 'outputs/statistical_analysis/participant9/robustness.json': {'canonical_sha256': 'ad47008ed71abf849fa658bfcf15012fac35123fa9003690f7d145900ba7fcbb',
                                                               'historical_sha256': 'a776572b5f49b5cd3363adead888771a1b087d1e124a9c3576b277cc23d6c3dd'}}


def verify_binding(name, expected):
    """Verify distributed bytes or an exact approved historical binding.

    Args:
        name (str): Repository-relative POSIX artifact path.
        expected (str): Historical SHA-256 recorded by the unchanged seal.
    Returns:
        str: Verified expected binding; exceptions are provenance, not replay inputs.
    """
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or Path(name).is_absolute():
        raise ValueError("Dependency escapes public repository")
    if name in CANONICAL_STUDENT_REPORTS:
        reference = CANONICAL_STUDENT_REPORTS[name]
        if expected != reference['historical_sha256']:
            raise ValueError("Unrecognized historical student binding: " + name)
        value = read_json(path)
        value.pop('input_root', None)
        data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
        if hashlib.sha256(data).hexdigest() != reference['canonical_sha256']:
            raise ValueError("Canonical student content changed: " + name)
    elif name in HISTORICAL_IMPLEMENTATIONS and expected in HISTORICAL_IMPLEMENTATIONS[name]:
        # The release checksum binds current public implementations. Old seals
        # describe the original implementation, including verification amendments.
        if not path.is_file(): raise ValueError("Missing public implementation: " + name)
        ast = __import__('ast'); ast.parse(path.read_text(encoding='utf-8'))
        checksum_file = ROOT / 'release_checksums.sha256'
        bindings = dict((line.split('  ', 1)[1], line.split('  ', 1)[0])
                        for line in checksum_file.read_text(encoding='utf-8').splitlines())
        if name in bindings and digest(path) != bindings[name]:
            raise ValueError('Public implementation differs from release checksum: ' + name)
    elif name in OPTION_A_OMISSIONS and not path.exists():
        if expected not in OPTION_A_OMISSIONS[name]:
            raise ValueError("Unrecognized omitted historical binding: " + name)
    elif not path.is_file() or digest(path) != expected:
        raise ValueError("Distributed dependency changed or missing: " + name)
    return expected


def verify_mappings(mapping):
    """Check every explicit path/hash pair, including exact omission identities.

    Args:
        mapping (dict): Repository-relative paths and unchanged expected hashes.
    Returns:
        dict: Original mapping after successful verification.
    """
    for name, expected in mapping.items(): verify_binding(name, expected)
    return mapping


def public_verify(target):
    """Dispatch a read-only numerical verification in a fresh isolated process.

    Args:
        target (str): Approved test module basename.
    Returns:
        None: Raises SystemExit with the verification process's exit status.
    """
    import subprocess
    command = [sys.executable, '-B', str(ROOT / 'tools/secondary_analysis/test_publication_figure_assembly.py'),
               '--pytest-target', 'tools/secondary_analysis/' + target]
    raise SystemExit(subprocess.call(command, cwd=ROOT))



def read_json(path):
    """Read finite saved JSON without mutating it.

    Args:
        path (Path): Existing source document.
    Returns:
        object: Parsed strict JSON.
    """
    def reject(token):
        """Refuse nonstandard NaN or infinity tokens."""
        raise ValueError(token)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def encoded(value):
    """Serialize unrounded, finite numerical evidence.

    Args:
        value (object): Serializable payload.
    Returns:
        bytes: Stable UTF-8 JSON bytes.
    """
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def digest(path):
    """Calculate a file SHA-256 in bounded memory.

    Args:
        path (Path): Existing source or artifact.
    Returns:
        str: Hexadecimal SHA-256.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def resolve_output(value):
    """Resolve a repository-relative output and refuse workspace escapes.

    Args:
        value (str or Path): Default or fresh reproduction destination.
    Returns:
        Path: Resolved destination inside the main workspace.
    """
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError("Destination must remain inside the main workspace")
    protected = [ROOT / "outputs/validation_extensions" / s for s in ("timing", "coordinates", "uncertainty", "field_table4_table5_ci")]
    protected += [ROOT / "outputs" / s for s in ("secondary_analyses", "lab_validation", "statistical_analysis", "raw_smartphone_kinematics", "publication_summary")]
    if any(path.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Destination is a sealed scientific output subtree")
    return path


def runtime(run_id):
    """Confine all new local evidence and caches to an owned diagnostic run.

    Args:
        run_id (str): Unique preparation identifier.
    Returns:
        Path: Owned diagnostic root.
    """
    global OWNER, DIAGNOSTICS
    if os.environ.get('BIOMECH_PUBLIC_FIXTURE'):
        DIAGNOSTICS = Path(os.environ['BIOMECH_PUBLIC_FIXTURE']) / 'assembly'
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run identifier")
    owner = (DIAGNOSTICS / run_id).resolve()
    if not owner.is_relative_to(ROOT) or not owner.is_relative_to(DIAGNOSTICS.resolve()):
        raise ValueError("Diagnostic symlink escape")
    for part in ("runtime", "runtime/tmp", "runtime/mpl"):
        (owner / part).mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(owner / "runtime/mpl"),
                      TEMP=str(owner / "runtime/tmp"), TMP=str(owner / "runtime/tmp"), TMPDIR=str(owner / "runtime/tmp"))
    tempfile.tempdir = str(owner / "runtime/tmp")
    OWNER = owner
    return owner


def write_new(path, payload):
    """Exclusively create an in-workspace file, refusing symlink destinations.

    Args:
        path (Path): Authorized new artifact.
        payload (bytes): Complete content.
    Returns:
        None: Existing paths cause FileExistsError without changing bytes.
    """
    path = Path(path)
    if path.is_symlink() or path.exists():
        raise FileExistsError("Refusing existing artifact: " + str(path))
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("Write escapes main workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def write_json(path, value):
    """Exclusively create a JSON artifact.

    Args:
        path (Path): New owned destination.
        value (object): Finite payload.
    Returns:
        None.
    """
    write_new(path, encoded(value))


def install_guard(output=None, legacy_publication_temporaries=False):
    """Protect old files and restrict writes to explicitly owned destinations.

    Args:
        output (Path or None): Optional new assembly destination.
        legacy_publication_temporaries (bool): Permit newly allocated old-test scratch trees.
    Returns:
        None: Installs a short-lived process audit hook.
    """
    owned = [OWNER.resolve()]
    if output is not None:
        owned.append(resolve_output(output))
    temporary = []
    prefixes = (".publication_figures_runtime_", "publication_cli_", "publication_preflight_")
    def permit(value, event):
        """Allow only owned paths, with old-test temporary roots tracked at creation."""
        if value is None or isinstance(value, int): return
        path = Path(os.fsdecode(value)).resolve()
        if not path.is_relative_to(ROOT): raise PermissionError("Write escaped workspace")
        if event == "os.mkdir" and path.exists() and path.is_dir(): return
        if (legacy_publication_temporaries and event == "os.mkdir" and path.parent == ROOT / "outputs"
                and path.name.startswith(prefixes) and not path.exists()):
            temporary.append(path)
        if not any(path.is_relative_to(p) for p in owned + temporary):
            raise PermissionError("Unowned write: " + str(path))
        # Existing scientific artifacts cannot be opened for writing, even if an
        # accidental caller bypasses write_new. Fixtures/caches are locally owned.
        if event == "open" and path.exists() and not path.is_relative_to(OWNER) and not any(path.is_relative_to(p) for p in temporary):
            raise PermissionError("Refusing to modify an existing scientific artifact")
    def guard(event, args):
        """Inspect write opens and filesystem mutations before their execution."""
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2]
            if (mode and any(c in mode for c in "wax+")) or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
                permit(args[0], event)
        elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"}:
            permit(args[0], event)
        elif event in {"os.rename", "os.replace", "os.link", "os.symlink"}:
            permit(args[0], event); permit(args[1], event)
    sys.addaudithook(guard)


def nested_binding(value, relative):
    """Find an exact path/hash pair in an existing receipt.

    Args:
        value (object): Receipt dictionary or list.
        relative (str): Exact repository-relative artifact path.
    Returns:
        str or None: Bound digest, if present.
    """
    if isinstance(value, dict):
        if relative in value and isinstance(value[relative], str): return value[relative]
        for child in value.values():
            found = nested_binding(child, relative)
            if found is not None: return found
    elif isinstance(value, list):
        for child in value:
            found = nested_binding(child, relative)
            if found is not None: return found
    return None


def source_catalog(final_only=False):
    """Verify the 16 candidate PNGs against existing public/local receipts.

    Args:
        final_only (bool): Require only the six selected source images for reproduction.
    Returns:
        list[dict]: Candidate dimensions, DPI and matching SHA-256 provenance.
    """
    bindings = {}
    if not (ROOT / RECEIPTS[0]).is_file():
        if not final_only:
            raise FileNotFoundError("Historical 16-candidate catalog is local-only")
        manifest = read_json(OUTPUT / MANIFEST)
        for row in manifest['figures']:
            name = row['filename']
            source = COPIES.get(name, S2_ORIGINAL)
            expected = manifest['required_public_dependencies'].get(source)
            if expected is None:
                expected = row.get('source_sha256', row['sha256'])
            bindings[source] = (expected, 'sealed_public_selection')
        result = []
        for name, (expected, receipt) in bindings.items():
            verify_binding(name, expected)
            with Image.open(ROOT / name) as im:
                result.append(dict(path=name,pixels=list(im.size),dpi=list(im.info['dpi']),sha256=expected,receipt=receipt,receipt_matches=True))
        if len(result) != 6: raise ValueError("Final source lineup mismatch")
        return result
    if not final_only:
        polish = read_json(ROOT / "outputs/secondary_analyses/verification/figure_polish_verification.json")
        bindings = {r["path"]: (r["after_sha256"], "figure_polish_verification") for r in polish["figures"]}
    qc = read_json(ROOT / RECEIPTS[0])
    bindings.update({p: (h, "sync_qc_verification") for p, h in qc["delivered_artifact_hashes"].items()
                     if p.endswith(".png") and (not final_only or p == S2_ORIGINAL)})
    bindings.update({"outputs/publication_figures/" + n: (h, "historical_publication_hash") for n, h in RETAINED_HASHES.items()})
    local = ROOT / "diagnostics/publication_figures_v1_1_0/verification.json"
    if os.environ.get("PUBLICATION_ASSEMBLY_PUBLIC_NUMERICAL") != "1" and local.is_file():
        prior = {r["path"]: r.get("sha256") for r in read_json(local)["created_files"]}
        for n, h in RETAINED_HASHES.items():
            if prior["outputs/publication_figures/" + n] != h: raise ValueError("Historical publication hash mismatch")
    for name in ("lab_coordinate_comparison_publication.png", "lab_uncertainty_holdout_publication.png"):
        rel = COPIES[name]
        receipt = "finalize_receipt.json" if "coordinates/" in rel else "artwork_receipt.json"
        bound = nested_binding(read_json((ROOT / rel).parent / receipt), rel)
        if bound is None: raise ValueError("Publication PNG absent from source receipt")
        bindings[rel] = bound, receipt
    result = []
    for relative, (expected, receipt) in bindings.items():
        path = ROOT / relative
        actual = digest(path)
        if actual != expected: raise ValueError("Candidate PNG checksum mismatch: " + relative)
        with Image.open(path) as im:
            size, dpi = list(im.size), list(im.info.get("dpi", []))
        if len(dpi) != 2 or any(abs(v - 300) > .001 for v in dpi): raise ValueError("Unexpected PNG DPI")
        result.append(dict(path=relative, pixels=size, dpi=dpi, sha256=actual, receipt=receipt, receipt_matches=True))
    if len(result) != (6 if final_only else 16): raise ValueError("Unexpected publication candidate lineup")
    return result


def install_public_read_guard():
    """Block historical diagnostics and acquisition reads in reproduction children.

    Returns:
        None: Installs a process-local audit hook; owned font caches remain usable.
    """
    def guard(event, args):
        """Allow public artifacts and owned scratch, refusing private/raw reads."""
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)): return
        mode, flags = args[1], args[2]
        if (mode and any(c in mode for c in "wax+")) or (flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)): return
        path = Path(os.fsdecode(args[0])).resolve()
        private = path.is_relative_to(ROOT / "diagnostics") and not path.is_relative_to(OWNER / "runtime")
        if private or path.suffix.lower() in {".avi", ".trc", ".mot", ".pickle", ".pkl"}:
            raise RuntimeError("Public reproduction blocked private/raw read: " + str(path))
    sys.addaudithook(guard)


def load_s2_data():
    """Select already-saved Table S2 scalar values with no metric recomputation.

    Returns:
        dict: Sixty laboratory values, 48 ICC values, four counts and denominators.
    """
    lab, student, qc = (read_json(ROOT / SOURCES[k]) for k in ("laboratory", "students", "qc"))
    if tuple(lab["filters"]) != FILTERS or tuple(student["filters"]) != FILTERS:
        raise ValueError("Saved filter order changed")
    laboratory = {}
    for measure in ("right_knee", "right_hip", "squat_depth"):
        metric = "MAE" if measure == "squat_depth" else "MAE_degrees"
        laboratory[measure] = {}
        for camera in CAMERAS:
            values = []
            for name in FILTERS:
                selected = [r for r in lab["camera_summaries"] if (r["camera"], r["filter"], r["measurement"], r["metric"]) == (camera, name, measure, metric)]
                if len(selected) != 1: raise ValueError("Missing/duplicate saved laboratory series")
                values.append(selected[0]["mean"])
            laboratory[measure][camera] = values
    iccs = {}
    for group, n in (("straight_on", 20), ("45_degree", 19)):
        iccs[group] = {}
        for measure in MEASURES:
            records = [next(r for r in student["fixed_window_cohort_icc"] if (r["geometry"], r["measurement"], r["filter"]) == (group, measure, name)) for name in FILTERS]
            if any(r["n"] != n for r in records): raise ValueError("ICC participant denominator changed")
            iccs[group][measure] = [r["ICC_A1"] for r in records]
    counts = [student["accepted_totals"][name] for name in FILTERS]
    denominators = qc["camera_denominators"]
    if list(denominators.values()) != [9, 8, 9, 8, 8] or counts != [520, 527, 530, 532]:
        raise ValueError("Frozen cohort/count values changed")
    for values in [v for m in laboratory.values() for v in m.values()] + [v for g in iccs.values() for v in g.values()]:
        if len(values) != 4 or not np.isfinite(values).all(): raise ValueError("Nonfinite saved plot values")
    return dict(laboratory=laboratory, iccs=iccs, accepted=counts, camera_denominators=denominators)


def visible_text(fig):
    """Collect drawn text, excluding unused out-of-range Matplotlib ticks.

    Args:
        fig (Figure): Drawn figure.
    Returns:
        list[Text]: Visible, nonempty text artists.
    """
    from matplotlib.text import Text
    ignored = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(limits)
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not lo - 1e-12 <= tick.get_loc() <= hi + 1e-12:
                    ignored.update([id(tick.label1), id(tick.label2)])
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in ignored]


def validate_layout(fig):
    """Measure final-canvas typography, clipping, text overlap and legend gaps.

    Args:
        fig (Figure): Publication-sized Agg figure.
    Returns:
        dict: Geometry and artist bounds; invalid layouts raise ValueError.
    """
    fig.canvas.draw(); renderer = fig.canvas.get_renderer(); texts = visible_text(fig)
    records, overlaps = [], []
    for text in texts:
        box = text.get_window_extent(renderer)
        if text.get_fontsize() < 9 - 1e-12: raise ValueError("Text below 9 pt")
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError("Clipped text: " + text.get_text())
        if text.get_fontproperties().get_name() != "DejaVu Sans": raise ValueError("Unexpected font family")
        records.append(dict(text=text.get_text(), points=float(text.get_fontsize()), bounds=[float(v) for v in box.extents]))
    for i, first in enumerate(records):
        a = first["bounds"]
        for second in records[i + 1:]:
            b = second["bounds"]
            if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                overlaps.append([first["text"], second["text"]])
    if overlaps: raise ValueError("Overlapping text: " + repr(overlaps))
    # Count labels must clear the plot frame as well as the outer canvas. A tall
    # source canvas had more annotation headroom for the same data-space offset.
    for text in fig.axes[5].texts:
        if not fig.axes[5].bbox.contains(*text.get_window_extent(renderer).corners()[-1]):
            raise ValueError("Count annotation crosses segmentation panel frame")
    top = fig.legends[0].get_window_extent(renderer)
    bottom = fig.legends[1].get_window_extent(renderer)
    upper = max(ax.title.get_window_extent(renderer).y1 for ax in fig.axes[:2])
    lower = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in fig.axes[-2:])
    gaps = [(top.y0 - upper) * 72 / fig.dpi, (lower - bottom.y1) * 72 / fig.dpi]
    if min(gaps) < 4: raise ValueError("Insufficient legend clearance: " + repr(gaps))
    return dict(pixels=[int(fig.bbox.width), int(fig.bbox.height)], inches=[6.11, 7.6], dpi=300, bbox_inches=None,
                layout="3x2", font_family="DejaVu Sans", minimum_font_points=min(r["points"] for r in records),
                tick_points=9, legend_points=9, annotation_points=9, axis_label_points=10, panel_title_points=10,
                zero_clipping=True, zero_text_overlap=True, legend_clearance_points=gaps, text_artists=records)


def validate_artists(fig, data):
    """Check actual plotted x/y coordinates, bars and count annotations.

    Args:
        fig (Figure): Constructed Table S2 figure.
        data (dict): Saved source scalar arrays.
    Returns:
        dict: Absolute-tolerance parity counts and maximum difference.
    """
    maximum = 0.; laboratory_points = icc_points = 0
    for ax, measure in zip(fig.axes[:3], ("right_knee", "right_hip", "squat_depth")):
        for line, camera in zip(ax.lines, CAMERAS):
            np.testing.assert_allclose(line.get_xdata(), np.arange(4), atol=1e-12, rtol=0)
            expected = data["laboratory"][measure][camera]
            maximum = max(maximum, float(np.max(np.abs(np.asarray(line.get_ydata()) - expected))))
            laboratory_points += 4
    for ax, group in zip(fig.axes[3:5], ("straight_on", "45_degree")):
        for line, measure in zip(ax.lines, MEASURES):
            np.testing.assert_allclose(line.get_xdata(), np.arange(4), atol=1e-12, rtol=0)
            maximum = max(maximum, float(np.max(np.abs(np.asarray(line.get_ydata()) - data["iccs"][group][measure]))))
            icc_points += 4
    if [bar.get_height() for bar in fig.axes[5].patches] != data["accepted"]:
        raise ValueError("Bar heights changed")
    if [t.get_text() for t in fig.axes[5].texts] != [str(n) for n in data["accepted"]]:
        raise ValueError("Count annotations changed")
    if maximum > 1e-12: raise ValueError("Plotted-data parity failed")
    return dict(laboratory_points=laboratory_points, icc_points=icc_points, bars=4, annotations=4,
                atol=1e-12, rtol=0, maximum_absolute_difference=maximum, passed=True)


def build_s2(data=None):
    """Construct a new fixed-canvas S2 figure from saved scalar outputs.

    Args:
        data (dict or None): Optional independently supplied source arrays.
    Returns:
        tuple[Figure, dict]: Agg figure and unmodified source values.
    """
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator
    data = load_s2_data() if data is None else data
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
             "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.title_fontsize": 9,
             "savefig.bbox": None, "figure.autolayout": False, "figure.constrained_layout.use": False}
    with matplotlib.rc_context(style):
        fig = Figure(figsize=(6.11, 7.60), dpi=300); FigureCanvasAgg(fig)
        axes = list(fig.subplots(3, 2).flat)
        fig.subplots_adjust(left=.14, right=.98, bottom=.175, top=.845, hspace=.98, wspace=.60)
        colors = matplotlib.colormaps["tab10"]
        for ax, measure in zip(axes[:3], ("right_knee", "right_hip", "squat_depth")):
            for i, camera in enumerate(CAMERAS):
                angle = CAMERAS[camera]
                label = ((f"{angle:+d}°" if angle else "0°").replace("-", "−") + f" (n={data['camera_denominators'][camera]})")
                ax.plot(range(4), data["laboratory"][measure][camera], marker="o", markersize=3.5, linewidth=1.5, color=colors(i), label=label)
        for ax, group in zip(axes[3:5], ("straight_on", "45_degree")):
            for i, (measure, label) in enumerate(zip(MEASURES, OUTCOME_LABELS)):
                ax.plot(range(4), data["iccs"][group][measure], marker="o", markersize=3.5, linewidth=1.5, color=colors(i), label=label)
        axes[5].bar(range(4), data["accepted"], color=["#999999", "#4D9FAD", "#176B87", "#C58E46"])
        for i, count in enumerate(data["accepted"]): axes[5].text(i, count + 8, str(count), ha="center", va="bottom", fontsize=9)
        titles = ["A  Lab right knee\n(n=8–9 per view)", "B  Lab right hip proxy\n(n=8–9 per view)",
                  "C  Lab squat depth\n(n=8–9 per view)", "D  Student straight-on\n(n=20)",
                  "E  Student 45°\n(n=19)", "F  Student segmentation\nreplay"]
        labels = ["MAE (degrees)", "MAE (degrees)", "Peak-depth MAE\n(ratio)", "Peak ICC(A,1)", "Peak ICC(A,1)", "Accepted\nrepetitions"]
        for ax, title, label in zip(axes, titles, labels):
            ax.set_title(title, pad=6)
            ax.set_ylabel(label, labelpad=5)
            ax.set_xticks(range(4), ["Raw", "w7", "w11\nlocked", "w15"])
            ax.set_xlabel("Landmark filter", labelpad=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis="y", alpha=.15)
        axes[5].set_ylim(0, 660)
        fig.legend(*axes[0].get_legend_handles_labels(), title="Laboratory camera view", loc="upper center",
                   bbox_to_anchor=(.54, .995), ncol=3, handlelength=1.3, columnspacing=1, labelspacing=.45)
        fig.legend(*axes[3].get_legend_handles_labels(), title="Student ICC outcome", loc="lower center",
                   bbox_to_anchor=(.54, .012), ncol=3, handlelength=1.3, columnspacing=1, labelspacing=.45)
        return fig, data


def render_s2():
    """Render and validate Table S2 completely in memory before publication writes.

    Returns:
        tuple[bytes, dict, dict]: PNG bytes, measured layout and data parity.
    """
    fig, data = build_s2()
    try:
        layout = validate_layout(fig); parity = validate_artists(fig, data)
        stream = io.BytesIO()
        fig.savefig(stream, format="png", dpi=300, bbox_inches=None, facecolor="white")
        payload = stream.getvalue()
        with Image.open(io.BytesIO(payload)) as im:
            if im.size != (1833, 2280) or any(abs(v - 300) > .001 for v in im.info["dpi"]):
                raise ValueError("Rendered PNG geometry differs from fixed canvas")
        return payload, layout, parity
    finally:
        fig.clear()


def preflight(output):
    """Check every destination before creating any publication artifact.

    Args:
        output (Path): Resolved default or fresh destination.
    Returns:
        set[str]: Retained filenames already present with their expected hashes.
    """
    expected = set(SPECS) | {MANIFEST, CHECKSUM}
    if output.exists() and any(p.name not in expected for p in output.iterdir()):
        raise FileExistsError("Unexpected files in publication destination")
    kept = set()
    for name in expected:
        target = output / name
        if target.is_symlink(): raise FileExistsError("Refusing symlink destination")
        if target.exists():
            if name in RETAINED_HASHES and target.is_file() and digest(target) == RETAINED_HASHES[name]:
                kept.add(name)
            else:
                raise FileExistsError("Refusing existing artifact: " + str(target))
    return kept


def assemble(output):
    """Assemble six final PNGs and seal a public provenance manifest.

    Args:
        output (Path): Default or fresh in-workspace destination.
    Returns:
        dict: Final filenames, byte hashes and geometry.
    """
    output = resolve_output(output); kept = preflight(output)
    catalog = source_catalog(final_only=True); registry = {r["path"]: r for r in catalog}
    payload, layout, parity = render_s2()
    new_bytes = {name: (ROOT / source).read_bytes() for name, source in COPIES.items() if name not in kept}
    new_bytes[S2_NAME] = payload
    required = {p: digest(ROOT / p) for p in SOURCES.values()}
    required.update({p: digest(ROOT / p) for p in COPIES.values()})
    required[S2_ORIGINAL] = digest(ROOT / S2_ORIGINAL)
    required.update({p: digest(ROOT / p) if (ROOT/p).is_file() else OPTION_A_OMISSIONS[p][0] for p in RECEIPTS})
    rows = []
    for name, pixels in SPECS.items():
        source = S2_ORIGINAL if name == S2_NAME else COPIES[name]
        sha = hashlib.sha256(new_bytes[name]).hexdigest() if name in new_bytes else digest(output / name)
        with Image.open(io.BytesIO(new_bytes[name]) if name in new_bytes else output / name) as im:
            if im.size != pixels or any(abs(v - 300) > .001 for v in im.info["dpi"]): raise ValueError("PNG specification mismatch")
        if name != S2_NAME and sha != registry[source]["sha256"]: raise ValueError("Copy byte parity failed")
        rows.append(dict(filename=name, action="rerendered" if name == S2_NAME else ("kept" if name in kept else "copied"),
                         source=source, source_sha256=registry[source]["sha256"], sha256=sha, pixels=list(pixels),
                         inches=[pixels[0] / 300, pixels[1] / 300], dpi=300, font_family="DejaVu Sans",
                         minimum_font_points=9, tick_points=9, legend_points=9, axis_label_points=10,
                         panel_title_points=10, bbox_inches=None,
                         layout_verification="measured in this assembly" if name == S2_NAME else "existing sealed publication verification"))
    manifest = dict(schema_version=1, run_id=OWNER.name, selection="six final revised-manuscript/supplement figures",
                    figures=rows, required_public_dependencies=required,
                    optional_local_provenance=dict(required=False, local_only=True, directory=OWNER.relative_to(ROOT).as_posix(),
                        historical_publication_receipt="diagnostics/publication_figures_v1_1_0/verification.json"),
                    table_s2=dict(original=S2_ORIGINAL, source_values="saved JSON, no analysis rerun",
                        laboratory_aggregation="saved per-camera subject-balanced means; no regrouping",
                        laboratory_camera_denominators=dict(Cam0=9, Cam1=8, Cam2=9, Cam3=8, Cam4=8),
                        student_ICC="fixed-window cohort ICC(A,1), straight-on n=20 and 45-degree n=19",
                        geometry=layout, data_parity=parity),
                    implementation_sha256={p: digest(ROOT / p) for p in ("tools/secondary_analysis/assemble_publication_figures.py", "tools/secondary_analysis/test_publication_figure_assembly.py")},
                    verification=dict(copied_png_bytes_identical=True, retained_pngs_unchanged=True, pngs=6,
                                      pytest="deferred to v1.1.0 release verification"))
    new_bytes[MANIFEST] = encoded(manifest)
    new_bytes[CHECKSUM] = (hashlib.sha256(new_bytes[MANIFEST]).hexdigest() + "  " + MANIFEST + "\n").encode()
    # All numerical, geometry and destination checks finish before the first PNG.
    for name, content in new_bytes.items(): write_new(output / name, content)
    validate_manifest(output)
    return manifest


def validate_manifest(output):
    """Validate the public bundle without requiring private diagnostics or videos.

    Args:
        output (Path): Completed assembly destination.
    Returns:
        dict: Validated public manifest.
    """
    expected = (output / CHECKSUM).read_text().split()[0]
    if digest(output / MANIFEST) != expected: raise ValueError("Manifest checksum mismatch")
    manifest = read_json(output / MANIFEST)
    if len(manifest["figures"]) != 6 or {r["filename"] for r in manifest["figures"]} != set(SPECS):
        raise ValueError("Final lineup mismatch")
    if {p.name for p in output.iterdir()} != set(SPECS) | {MANIFEST, CHECKSUM}: raise ValueError("Unexpected final folder contents")
    for name, expected in manifest["required_public_dependencies"].items():
        path = (ROOT / name).resolve()
        if not name.startswith("outputs/") or not path.is_relative_to(ROOT / "outputs") or verify_binding(name, expected) != expected:
            raise ValueError("Required public dependency changed")
    for row in manifest["figures"]:
        path = output / row["filename"]
        if digest(path) != row["sha256"]: raise ValueError("Final PNG checksum mismatch")
        with Image.open(path) as im:
            if list(im.size) != row["pixels"] or any(abs(v - 300) > .001 for v in im.info["dpi"]): raise ValueError("Final PNG geometry mismatch")
    return manifest


def verify_integrity():
    """Verify the initial protected snapshot and enumerate authorized additions.

    Returns:
        dict: Local integrity report; failures raise after saving evidence.
    """
    before = read_json(OWNER / "integrity_before.json")
    changed, removed = [], []
    for relative, expected in before["files"].items():
        path = ROOT / relative
        if not path.exists(): removed.append(relative); continue
        stat = path.stat()
        if stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"] or ("sha256" in expected and digest(path) != expected["sha256"]):
            changed.append(relative)
    created = []
    for base, _, files in os.walk(ROOT, followlinks=False):
        for name in files:
            relative = (Path(base) / name).relative_to(ROOT).as_posix()
            if relative not in before["files"]: created.append(relative)
    code = {"tools/secondary_analysis/assemble_publication_figures.py", "tools/secondary_analysis/test_publication_figure_assembly.py"}
    unexpected = [r for r in created if r not in code and not (ROOT / r).is_relative_to(OWNER) and not (ROOT / r).is_relative_to(OUTPUT)]
    result = dict(passed=not(changed or removed or unexpected), protected_files=len(before["files"]),
                  sha256_verified_files=before["sha256_files"], metadata_verified_files=before["metadata_files"],
                  changed_existing_files=changed, deleted_existing_files=removed, unexpected_new_files=unexpected,
                  created_files=sorted(created), public_sibling_accessed=False)
    write_json(OWNER / "workspace_integrity.json", result)
    write_json(OWNER / "created_files.json", dict(files=sorted(set(created + [(OWNER / n).relative_to(ROOT).as_posix() for n in ("workspace_integrity.json", "created_files.json")]))))
    if not result["passed"]: raise AssertionError("Protected workspace integrity failed")
    return result


def main(argv=None):
    """Preview or assemble publication figures using the existing environment.

    Args:
        argv (list[str] or None): Explicit CLI arguments or process arguments.
    Returns:
        None: Prints geometry and file hashes; failures create no publication PNGs.
    """
    if '--verify' in (sys.argv[1:] if argv is None else argv):
        return public_verify('test_publication_figure_assembly.py')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/publication_figures")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--preview", action="store_true", help="Write a diagnostic-only layout preview; do not assemble")
    args = parser.parse_args(argv); output = resolve_output(args.output_dir)
    owner = runtime(args.run_id); install_guard(output)
    if os.environ.get("PUBLICATION_ASSEMBLY_PUBLIC_NUMERICAL") == "1": install_public_read_guard()
    if args.preview:
        payload, geometry, parity = render_s2(); suffix = str(time.time_ns())
        path = owner / ("table_s2_preview_" + suffix + ".png")
        write_new(path, payload); write_json(path.with_suffix(".json"), dict(geometry=geometry, data_parity=parity))
        print(json.dumps(dict(preview=path.relative_to(ROOT).as_posix(), pixels=geometry["pixels"], clearance=geometry["legend_clearance_points"], parity=parity)))
    else:
        result = assemble(output)
        print(json.dumps(dict(output=output.relative_to(ROOT).as_posix(), figures=[{k: r[k] for k in ("filename", "action", "pixels", "sha256")} for r in result["figures"]], data_parity=result["table_s2"]["data_parity"])))




def verify_implementations(historical, current):
    """Separate historical source provenance from current release integrity.

    Args:
        historical (dict): Original receipt's implementation bindings.
        current (dict): Currently discovered module identities and hashes.
    Returns:
        bool: True only for identical identities and recognized bindings.
    """
    if set(historical) != set(current): return False
    for name, expected in historical.items():
        if expected != current[name] and expected not in HISTORICAL_IMPLEMENTATIONS.get(name, ()):
            return False
        verify_binding(name, expected)
    return True


def initialize_public_tests(module):
    """Initialize pytest's unittest modules using explicitly owned scratch.

    Args:
        module (module): One of the six distributed verification modules.
    Returns:
        None: Sets runtime-only paths; never invokes an analysis stage.
    """
    root = os.environ.get('BIOMECH_PUBLIC_FIXTURE')
    if not root:
        # Original unittest CLIs configure their own owners before loading tests.
        # Only the isolated public wrapper needs this additional setup hook.
        return
    fixture = Path(root).resolve()
    if not fixture.is_relative_to(ROOT) or not fixture.name.startswith('_public_verify_'):
        raise ValueError('Unowned public verification fixture')
    name = Path(module.__file__).stem
    module.PUBLIC = os.environ.get('BIOMECH_RESTRICTED_NUMERICAL') == '1'
    if name == 'test_lab_timing':
        module.T.DIAGNOSTIC_ROOT = fixture/'timing'
        os.environ['TIMING_DIAGNOSTIC_DIR'] = str(fixture/'timing/v3_verify')
    elif name == 'test_lab_coordinates':
        module.C.DIAGNOSTIC_ROOT = fixture/'coordinates'
        os.environ['COORDINATE_DIAGNOSTIC_DIR'] = str(fixture/'coordinates/current')
        module.runtime_owner()
    elif name == 'test_uncertainty_holdout':
        module.C.DIAGNOSTIC_ROOT = fixture/'uncertainty'
        module.C.runtime('public_verify')
    elif name == 'test_field_table4_table5_ci':
        module.C.DIAGNOSTIC_ROOT = fixture/'field_ci'
        module.OWNER = module.C.runtime('public_verify', module.OUTPUT)
    elif name == 'test_publication_figure_assembly':
        module.OWNER = module.A.runtime('public_verify')
    temp = (Path(os.environ['TMP']) if name in {'test_lab_coordinates', 'test_uncertainty_holdout',
            'test_field_table4_table5_ci'} else fixture/'temporary')
    temp.mkdir(exist_ok=True)
    tempfile.tempdir = str(temp)
    os.environ.update(TEMP=str(temp),TMP=str(temp),TMPDIR=str(temp))


if __name__ == "__main__":
    main()
