# Quantum_CHSH_Inequality V1 
# CHSH - CLAUSER-HORNE-SHIMONY-HOLT



# =====================================================================
# Quantum_CHSH_Inequality_V1.py
# =====================================================================
#
# CLAUSER - HORNE - SHIMONY - HOLT
#
# IBM Quantum CHSH Inequality
#
# Quantum Bell State
# Four Measurement Settings
# Adaptive Pair Measurement Angles
# Quantum CHSH Correlations
# Disjoint Pair Interaction Distribution
# Exact Partition Function
# Exact Global MAP
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# Lokalna simulacija kvantnog kola.
# Bez izvrsavanja na fizickom kvantnom racunaru.
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math
import hashlib
import itertools
import re

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# =====================================================================
# REPRODUKTIVNOST
# =====================================================================

random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_PAIRS = math.comb(N_NUMBERS, 2)

N_DRAW_PAIRS = math.comb(DRAW_SIZE, 2)

N_INTERACTIONS = 3 * math.comb(DRAW_SIZE, 4)

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_ROWS = 150

N_CONTEXTS = 9

DETAILS = False
RUN_INTERNAL_CHECKS = True

MAP_BATCH_SIZE = 32768

EPS = 1.0e-14

LINE = "=" * 66


# =====================================================================
# INDEKSI SVIH 741 PAROVA
# =====================================================================

PAIR_I, PAIR_J = np.triu_indices(
    N_NUMBERS,
    k=1
)

PAIR_I = PAIR_I.astype(np.int64)
PAIR_J = PAIR_J.astype(np.int64)

PAIR_IDS = np.arange(
    N_PAIRS,
    dtype=np.int64
)

PAIR_LOOKUP = np.full(
    (N_NUMBERS, N_NUMBERS),
    -1,
    dtype=np.int64
)

PAIR_LOOKUP[PAIR_I, PAIR_J] = PAIR_IDS
PAIR_LOOKUP[PAIR_J, PAIR_I] = PAIR_IDS

LOCAL_I, LOCAL_J = np.triu_indices(
    DRAW_SIZE,
    k=1
)

LOCAL_I = LOCAL_I.astype(np.int64)
LOCAL_J = LOCAL_J.astype(np.int64)


# =====================================================================
# PARAMETRI
# =====================================================================

@dataclass(frozen=True)
class Configuration:

    pair_strength: float
    context_strength: float
    angular_gain: float


CONFIGURATIONS = (

    Configuration(64.0, 64.0, 0.20),
    Configuration(64.0, 64.0, 0.45),
    Configuration(64.0, 64.0, 0.80),

    Configuration(192.0, 128.0, 0.20),
    Configuration(192.0, 128.0, 0.45),
    Configuration(192.0, 128.0, 0.80),

    Configuration(512.0, 256.0, 0.20),
    Configuration(512.0, 256.0, 0.45),
    Configuration(512.0, 256.0, 0.80),

    Configuration(1024.0, 512.0, 0.20),
    Configuration(1024.0, 512.0, 0.45),
    Configuration(1024.0, 512.0, 0.80),

    Configuration(2048.0, 1024.0, 0.20),
    Configuration(2048.0, 1024.0, 0.45),
    Configuration(2048.0, 1024.0, 0.80),

)


# =====================================================================
# POMOCNE FUNKCIJE
# =====================================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(value)
        for value in combination
    )

    if not values:

        return 0

    longest = 1
    current = 1

    for previous, value in zip(
        values[:-1],
        values[1:]
    ):

        if value == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(longest, current)

    return longest


def validate_combination(combination):

    require(
        len(combination) == DRAW_SIZE,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == DRAW_SIZE,
        "NEXT sadrzi duplikate."
    )

    require(
        all(
            1 <= int(x) <= N_NUMBERS
            for x in combination
        ),
        "NEXT ima broj izvan intervala 1-39."
    )

    require(
        maximum_run(combination) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja."
    )


def make_signature(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        value = np.ascontiguousarray(array)

        digest.update(
            str(value.shape).encode("ascii")
        )

        digest.update(value.tobytes())

    return digest.hexdigest()


# =====================================================================
# UCITAVANJE CSV PODATAKA
# =====================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        for line_number, raw in enumerate(handle, 1):

            line = raw.strip()

            if not line:

                continue

            line = line.replace('"', "")

            parts = [

                item

                for item in re.split(
                    r"[,;\s|]+",
                    line
                )

                if item

            ]

            if len(parts) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem 7 brojeva, dobijeno {len(parts)}."
                )

            try:

                values = tuple(
                    int(item)
                    for item in parts
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(values)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplirani brojevi."
                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(tuple(sorted(values)))

    if len(rows) < MIN_ROWS:

        raise ValueError(
            f"{path.name}: nedovoljno istorijskih kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


# =====================================================================
# BINARNA REPREZENTACIJA KOLA
# =====================================================================

def encode_draws(draws):

    n = len(draws)

    encoded = np.zeros(
        (n, N_NUMBERS),
        dtype=np.uint8
    )

    encoded[
        np.arange(n)[:, None],
        draws - 1
    ] = 1

    require(
        np.all(encoded.sum(axis=1) == DRAW_SIZE),
        "Neispravno kodiranje kombinacija."
    )

    return encoded


def encode_pairs(encoded):

    pairs = (

        encoded[:, PAIR_I] *

        encoded[:, PAIR_J]

    ).astype(np.uint8)

    require(
        np.all(
            pairs.sum(axis=1) == N_DRAW_PAIRS
        ),
        "Kolo nema tacno 21 par."
    )

    return pairs


def draw_pair_indices(draws):

    zero_based = draws.astype(np.int64) - 1

    pair_indices = PAIR_LOOKUP[

        zero_based[:, LOCAL_I],

        zero_based[:, LOCAL_J]

    ]

    require(
        np.all(pair_indices >= 0),
        "Neispravan indeks para."
    )

    return pair_indices


# =====================================================================
# ISTORIJSKI KONTEKST PAROVA
# =====================================================================
#
# Svaki par ima dva vremenska merenja.
#
# Prvi kontekst:
#     Koliko clanova para je bilo u prethodnom kolu?
#
# Drugi kontekst:
#     Koliko clanova para je bilo u pretprethodnom kolu?
#
# Svako merenje daje 0, 1 ili 2.
#
# Ukupno 3 x 3 = 9 konteksta.
#
# Za prvi raspolozivi prelaz nedostajuci drugi kontekst
# zamenjuje se prvim poznatim stanjem.
#
# Nijedan buduci rezultat ne koristi se kao ulaz.
#
# =====================================================================

def build_pair_contexts(encoded):

    n = len(encoded)

    counts = (

        encoded[:, PAIR_I] +

        encoded[:, PAIR_J]

    ).astype(np.uint8)

    contexts = np.empty(
        (n, N_PAIRS),
        dtype=np.uint8
    )

    contexts[0] = (

        3 * counts[0] +

        counts[0]

    )

    if n > 1:

        contexts[1:] = (

            3 * counts[1:] +

            counts[:-1]

        )

    require(
        int(contexts.min()) >= 0 and
        int(contexts.max()) < N_CONTEXTS,
        "Istorijski kontekst izvan dozvoljenih granica."
    )

    # contexts[t] predvidja kolo t+1.
    # contexts[-1] predvidja NEXT.

    return contexts


# =====================================================================
# EMPIRIJSKO UCENJE USLOVNIH MOMENATA PAROVA
# =====================================================================

@dataclass
class PairStatistics:

    sample_count: int

    pair_success: np.ndarray

    context_total: np.ndarray
    context_success: np.ndarray

    pooled_rate: np.ndarray

    global_rate: float


def fit_pair_statistics(
    contexts,
    pair_targets
):

    require(
        contexts.shape == pair_targets.shape,
        "Konteksti i ciljni parovi nisu poravnati."
    )

    n, width = contexts.shape

    require(
        width == N_PAIRS,
        "Pogresan broj parova."
    )

    total = np.zeros(
        (N_PAIRS, N_CONTEXTS),
        dtype=np.float64
    )

    success = np.zeros_like(total)

    for context in range(N_CONTEXTS):

        mask = contexts == context

        total[:, context] = mask.sum(
            axis=0,
            dtype=np.int64
        )

        success[:, context] = np.sum(

            mask & (pair_targets != 0),

            axis=0,

            dtype=np.int64

        )

    pair_success = pair_targets.sum(
        axis=0,
        dtype=np.float64
    )

    global_rate = float(
        pair_targets.mean()
    )

    pooled_total = total.sum(axis=0)

    pooled_success = success.sum(axis=0)

    pooled_rate = np.divide(

        pooled_success,

        pooled_total,

        out=np.full(
            N_CONTEXTS,
            global_rate,
            dtype=np.float64
        ),

        where=pooled_total > 0

    )

    require(
        np.allclose(
            total.sum(axis=1),
            n
        ),
        "Broj istorijskih stanja nije ispravan."
    )

    require(
        np.allclose(
            success.sum(axis=1),
            pair_success
        ),
        "Neslaganje broja pozitivnih parova."
    )

    require(
        0.0 < global_rate < 1.0,
        "Degenerisana globalna statistika."
    )

    return PairStatistics(

        sample_count=n,

        pair_success=pair_success,

        context_total=total,

        context_success=success,

        pooled_rate=pooled_rate,

        global_rate=global_rate

    )


# =====================================================================
# ADAPTIVNA GEOMETRIJA MERNIH UGLOVA
# =====================================================================
#
# Za svaki od 741 parova uci se devet uslovnih procena.
#
# Prvo se procenjuje dugorocna sklonost para.
#
# Zatim se procenjuje relativna sklonost para u konkretnom
# vremenskom kontekstu.
#
# Logaritamski odnos pretvara se u ugao merenja.
#
# Ogranicena tanh transformacija cuva monotonost
# u izabranom delu CHSH merne krive.
#
# =====================================================================

def learn_measurement_angles(
    statistics,
    configuration
):

    pair_strength = configuration.pair_strength

    context_strength = configuration.context_strength

    global_rate = statistics.global_rate

    pair_rate = (

        statistics.pair_success +

        pair_strength * global_rate

    ) / (

        statistics.sample_count +

        pair_strength

    )

    pooled = np.clip(
        statistics.pooled_rate,
        EPS,
        1.0 - EPS
    )

    pair_rate = np.clip(
        pair_rate,
        EPS,
        1.0 - EPS
    )

    # Geometrijsko povezivanje globalnog i kontekstualnog odnosa.

    prior_odds = (

        pair_rate[:, None] /

        (1.0 - pair_rate[:, None])

    )

    context_odds = (

        pooled[None, :] /

        (1.0 - pooled[None, :])

    )

    global_odds = (
        global_rate /
        (1.0 - global_rate)
    )

    prior_odds = (
        prior_odds *
        context_odds /
        global_odds
    )

    prior_rate = (
        prior_odds /
        (1.0 + prior_odds)
    )

    conditional_rate = (

        statistics.context_success +

        context_strength * prior_rate

    ) / (

        statistics.context_total +

        context_strength

    )

    conditional_rate = np.clip(
        conditional_rate,
        EPS,
        1.0 - EPS
    )

    conditional_odds = (

        conditional_rate /

        (1.0 - conditional_rate)

    )

    log_relative_odds = np.log(

        conditional_odds /

        global_odds

    )

    # Za primenjenu CHSH geometriju:
    #
    # S(theta) =
    #     2.5 cos(theta)
    #     - sqrt(3)/2 sin(theta)
    #
    # Izbor sredista daje S(theta_center) = 0.
    #
    # Istorijska informacija odredjuje pomeraj ugla.

    theta_center = math.atan2(
        2.5,
        math.sqrt(3.0) / 2.0
    )

    displacement = (

        1.20 *

        np.tanh(

            configuration.angular_gain *

            log_relative_odds

        )

    )

    angles = (
        theta_center -
        displacement
    )

    require(
        angles.shape == (N_PAIRS, N_CONTEXTS),
        "Neispravne dimenzije mernih uglova."
    )

    require(
        np.all(np.isfinite(angles)),
        "Neispravan merni ugao."
    )

    return angles


# =====================================================================
# QUANTUM CHSH
# =====================================================================
#
# Bellovo stanje:
#
#     |Phi+> = (|00> + |11>) / sqrt(2)
#
# Alice:
#
#     A0 = theta
#     A1 = theta + pi/3
#
# Bob:
#
#     B0 = 0
#     B1 = -pi/3
#
# CHSH:
#
#     S = E00 + E01 + E10 - E11
#
# Svaka korelacija dobija se iz Bornovih verovatnoca.
#
#     E = P00 + P11 - P01 - P10
#
# Koristimo egzaktno amplitudno razlaganje RY(theta).
#
#     RY(theta) =
#         cos(theta/2) I
#         + sin(theta/2) RY(pi)
#
# Qiskit racuna bazne amplitude svih mernih kola.
#
# Njihova koherentna kombinacija daje amplitude za svih
# 741 x 9 razlicitih naucenih uglova.
#
# Ovim izbegavamo desetine hiljada ponovljenih konstrukcija
# istog dvokubitnog kola.
#
# =====================================================================

class QuantumCHSH:

    def __init__(self):

        self.alpha_offsets = (

            0.0,

            math.pi / 3.0

        )

        self.beta_offsets = (

            0.0,

            -math.pi / 3.0

        )

        self.settings = (

            (0, 0),

            (0, 1),

            (1, 0),

            (1, 1)

        )

        self.signs = np.array(

            [1.0, 1.0, 1.0, -1.0],

            dtype=np.float64

        )

        self.parity = np.array(

            [1.0, -1.0, -1.0, 1.0],

            dtype=np.float64

        )

        self.bell_basis = self.build_basis(
            preparation="bell"
        )

        self.zero_basis = self.build_basis(
            preparation="zero"
        )

        self.one_basis = self.build_basis(
            preparation="one"
        )

    def circuit(
        self,
        theta,
        alice_setting,
        bob_setting,
        preparation
    ):

        qc = QuantumCircuit(2)

        if preparation == "bell":

            qc.h(0)
            qc.cx(0, 1)

        elif preparation == "zero":

            pass

        elif preparation == "one":

            qc.x(0)
            qc.x(1)

        else:

            raise ValueError(
                "Nepoznata priprema kvantnog stanja."
            )

        alpha = (
            float(theta) +
            self.alpha_offsets[alice_setting]
        )

        beta = self.beta_offsets[bob_setting]

        qc.ry(-alpha, 0)

        qc.ry(-beta, 1)

        return qc

    def direct_amplitudes(
        self,
        theta,
        alice_setting,
        bob_setting,
        preparation="bell"
    ):

        qc = self.circuit(

            theta,

            alice_setting,

            bob_setting,

            preparation

        )

        state = Statevector.from_instruction(qc)

        amplitudes = np.asarray(

            state.data,

            dtype=np.complex128

        )

        norm = float(
            np.vdot(
                amplitudes,
                amplitudes
            ).real
        )

        require(
            abs(norm - 1.0) < 1.0e-11,
            "Qiskit stanje nije normalizovano."
        )

        return amplitudes

    def build_basis(
        self,
        preparation
    ):

        basis = np.empty(

            (4, 2, 4),

            dtype=np.complex128

        )

        for index, (
            alice_setting,
            bob_setting
        ) in enumerate(self.settings):

            basis[index, 0] = (
                self.direct_amplitudes(

                    0.0,

                    alice_setting,

                    bob_setting,

                    preparation

                )
            )

            basis[index, 1] = (
                self.direct_amplitudes(

                    math.pi,

                    alice_setting,

                    bob_setting,

                    preparation

                )
            )

        return basis

    def correlations_from_basis(
        self,
        angles,
        basis
    ):

        angles = np.asarray(
            angles,
            dtype=np.float64
        )

        original_shape = angles.shape

        flat = angles.reshape(-1)

        cosine = np.cos(
            flat / 2.0
        )[:, None]

        sine = np.sin(
            flat / 2.0
        )[:, None]

        correlations = np.empty(

            (len(flat), 4),

            dtype=np.float64

        )

        for setting in range(4):

            # Koherentno povezivanje Qiskit amplituda.

            amplitudes = (

                cosine * basis[setting, 0][None, :] +

                sine * basis[setting, 1][None, :]

            )

            born = (

                amplitudes.real ** 2 +

                amplitudes.imag ** 2

            )

            require(
                np.allclose(
                    born.sum(axis=1),
                    1.0,
                    atol=1.0e-10,
                    rtol=0.0
                ),
                "CHSH amplitude nisu normalizovane."
            )

            correlations[:, setting] = (

                born[:, 0] +

                born[:, 3] -

                born[:, 1] -

                born[:, 2]

            )

        require(
            np.max(np.abs(correlations)) <= 1.0 + 1.0e-10,
            "CHSH korelacija izvan intervala [-1,1]."
        )

        return correlations.reshape(
            original_shape + (4,)
        )

    def bell_correlations(
        self,
        angles
    ):

        return self.correlations_from_basis(

            angles,

            self.bell_basis

        )

    def dephased_correlations(
        self,
        angles
    ):

        # Potpuna dekoherencija Bellovog stanja:
        #
        # rho = 1/2 |00><00| + 1/2 |11><11|
        #
        # Dijagonalne populacije ostaju iste.
        # Koherentni clanovi izmedju |00> i |11> nestaju.

        zero = self.correlations_from_basis(

            angles,

            self.zero_basis

        )

        one = self.correlations_from_basis(

            angles,

            self.one_basis

        )

        return (
            0.5 * zero +
            0.5 * one
        )

    def witness(
        self,
        correlations
    ):

        return (

            correlations[..., 0] +

            correlations[..., 1] +

            correlations[..., 2] -

            correlations[..., 3]

        )

    def evaluate(
        self,
        angles,
        coherent=True
    ):

        if coherent:

            correlations = self.bell_correlations(
                angles
            )

        else:

            correlations = self.dephased_correlations(
                angles
            )

        witness = self.witness(
            correlations
        )

        if coherent:

            limit = 2.0 * math.sqrt(2.0)

        else:

            limit = 2.0

        require(
            np.max(np.abs(witness)) <= limit + 1.0e-9,
            "CHSH vrednost prelazi dozvoljenu granicu."
        )

        return witness, correlations


# =====================================================================
# CHSH GAME RESPONSE
# =====================================================================
#
# Za jednako zastupljena cetiri merna podesavanja,
# verovatnoca uspeha u CHSH igri iznosi:
#
#     P_win = 1/2 + S/8
#
# U prediktivni model ulazi odnos:
#
#     P_win / (1 - P_win)
#
# Ovo je pozitivna mera interakcije para.
#
# Verovatnoca loto kombinacije dobija se tek nakon
# zajednicke normalizacije svih sedmorki.
#
# =====================================================================

def chsh_pair_activity(witness):

    win_probability = (
        0.5 +
        witness / 8.0
    )

    require(
        np.all(win_probability > 0.0) and
        np.all(win_probability < 1.0),
        "Neispravna CHSH game verovatnoca."
    )

    activity = (

        win_probability /

        (1.0 - win_probability)

    )

    require(
        np.all(np.isfinite(activity)) and
        np.all(activity > 0.0),
        "Neispravna CHSH aktivnost para."
    )

    return activity


# =====================================================================
# PREDIKTIVNI MODEL
# =====================================================================

@dataclass
class CHSHModel:

    configuration: Configuration

    angles: np.ndarray

    witness: np.ndarray

    activity: np.ndarray

    dephased_witness: np.ndarray

    dephased_activity: np.ndarray


def build_model(
    statistics,
    configuration,
    quantum
):

    angles = learn_measurement_angles(

        statistics,

        configuration

    )

    witness, _ = quantum.evaluate(

        angles,

        coherent=True

    )

    dephased_witness, _ = quantum.evaluate(

        angles,

        coherent=False

    )

    activity = chsh_pair_activity(
        witness
    )

    dephased_activity = chsh_pair_activity(
        dephased_witness
    )

    return CHSHModel(

        configuration=configuration,

        angles=angles,

        witness=witness,

        activity=activity,

        dephased_witness=dephased_witness,

        dephased_activity=dephased_activity

    )


def active_pair_values(
    table,
    contexts
):

    contexts = np.asarray(
        contexts,
        dtype=np.int64
    )

    return table[
        PAIR_IDS,
        contexts
    ]


# =====================================================================
# ZAJEDNICKA RASPODELA DISJUNKTNIH PAROVA
# =====================================================================
#
# Za kombinaciju C od sedam brojeva postoji:
#
#     21 par
#
# Za svaku cetvorku brojeva postoje tri nacina
# podele na dva disjunktna para:
#
#     (a,b)(c,d)
#     (a,c)(b,d)
#     (a,d)(b,c)
#
# Ukupno:
#
#     3 * C(7,4) = 105 interakcija.
#
# Nenormalizovana masa kombinacije:
#
# F(C) = suma A_ij * A_kl
#
# gde parovi nemaju zajednicki broj.
#
# Svaki od 21 para ucestvuje u 10 proizvoda.
#
# =====================================================================


# =====================================================================
# EGZAKTNA ALGEBARSKA IDENTICNOST
# =====================================================================
#
# E = zbir svih tezina grana
#
# Q = zbir kvadrata tezina grana
#
# d_i = zbir tezina svih grana koje dodiruju i
#
# Suma svih proizvoda disjunktnih parova:
#
#     D = (E^2 + Q - suma(d_i^2)) / 2
#
# Identicnost se koristi i za sedmorku
# i za svih 39 brojeva.
#
# =====================================================================

def disjoint_pair_mass(
    edge_values,
    vertex_count,
    left,
    right
):

    edge_values = np.asarray(
        edge_values,
        dtype=np.float64
    )

    if edge_values.ndim == 1:

        edge_values = edge_values[None, :]

    batch, edges = edge_values.shape

    require(
        edges == len(left) == len(right),
        "Neispravne dimenzije grana."
    )

    edge_sum = edge_values.sum(axis=1)

    square_sum = np.einsum(

        "ij,ij->i",

        edge_values,

        edge_values

    )

    degrees = np.zeros(

        (batch, vertex_count),

        dtype=np.float64

    )

    for edge in range(edges):

        values = edge_values[:, edge]

        degrees[:, int(left[edge])] += values

        degrees[:, int(right[edge])] += values

    degree_square_sum = np.einsum(

        "ij,ij->i",

        degrees,

        degrees

    )

    mass = 0.5 * (

        edge_sum ** 2 +

        square_sum -

        degree_square_sum

    )

    require(
        np.all(np.isfinite(mass)),
        "Nekonacna masa disjunktnih parova."
    )

    require(
        np.all(mass >= -1.0e-8),
        "Negativna masa disjunktnih parova."
    )

    return np.maximum(mass, 0.0)


# =====================================================================
# EXACT PARTITION FUNCTION
# =====================================================================
#
# Svaki proizvod dve disjunktne grane koristi cetiri broja.
#
# Preostala tri broja mogu se izabrati na:
#
#     C(39-4, 7-4) = C(35,3)
#
# nacina.
#
# Zato je:
#
#     Z = C(35,3) * D_39
#
# Normalizacija obuhvata sve sedmorke.
#
# Ogranicenje uzastopnih brojeva primenjuje se
# iskljucivo na trazenje NEXT maksimuma.
#
# Tako istorijski rezultati ostaju validni za NLL.
#
# =====================================================================

def exact_partition_function(
    pair_values
):

    mass = disjoint_pair_mass(

        pair_values,

        N_NUMBERS,

        PAIR_I,

        PAIR_J

    )

    multiplicity = math.comb(

        N_NUMBERS - 4,

        DRAW_SIZE - 4

    )

    partition = multiplicity * mass

    require(
        np.all(np.isfinite(partition)) and
        np.all(partition > 0.0),
        "Neispravan normalizacioni faktor."
    )

    return partition


# =====================================================================
# MASA POSMATRANIH SEDMORKI
# =====================================================================

def observed_masses(
    pair_values,
    target_pairs
):

    selected_values = np.take_along_axis(

        pair_values,

        target_pairs,

        axis=1

    )

    masses = disjoint_pair_mass(

        selected_values,

        DRAW_SIZE,

        LOCAL_I,

        LOCAL_J

    )

    require(
        np.all(masses > 0.0),
        "Posmatrana sedmorka ima nultu masu."
    )

    return masses


# =====================================================================
# NEGATIVE LOG LIKELIHOOD
# =====================================================================

def score_model(
    model,
    contexts,
    target_pairs,
    coherent=True
):

    if coherent:

        table = model.activity

    else:

        table = model.dephased_activity

    pair_values = active_pair_values(

        table,

        contexts

    )

    numerator = observed_masses(

        pair_values,

        target_pairs

    )

    denominator = exact_partition_function(

        pair_values

    )

    require(
        np.all(
            numerator <= denominator * (1.0 + 1.0e-10)
        ),
        "Masa kombinacije veca je od ukupne mase."
    )

    log_probability = (

        np.log(numerator) -

        np.log(denominator)

    )

    nll = -float(
        np.mean(log_probability)
    )

    require(
        math.isfinite(nll),
        "NLL nije konacan."
    )

    return nll


# =====================================================================
# HRONOLOSKA VALIDACIJA
# =====================================================================

def select_configuration(
    train_contexts,
    train_pair_targets,
    validation_contexts,
    validation_target_pairs,
    quantum
):

    statistics = fit_pair_statistics(

        train_contexts,

        train_pair_targets

    )

    best_configuration = None

    best_nll = math.inf

    scores = []

    for configuration in CONFIGURATIONS:

        model = build_model(

            statistics,

            configuration,

            quantum

        )

        nll = score_model(

            model,

            validation_contexts,

            validation_target_pairs,

            coherent=True

        )

        scores.append(

            (
                configuration,

                nll
            )

        )

        if nll < best_nll:

            best_nll = nll

            best_configuration = configuration

    require(
        best_configuration is not None,
        "Validacija nije izabrala konfiguraciju."
    )

    return (

        best_configuration,

        best_nll,

        scores

    )


# =====================================================================
# MATRICA AKTIVNOSTI PAROVA
# =====================================================================

def pair_activity_matrix(
    pair_values
):

    matrix = np.zeros(

        (N_NUMBERS, N_NUMBERS),

        dtype=np.float64

    )

    matrix[PAIR_I, PAIR_J] = pair_values

    matrix[PAIR_J, PAIR_I] = pair_values

    require(
        np.allclose(
            matrix,
            matrix.T,
            atol=1.0e-13,
            rtol=0.0
        ),
        "Matrica aktivnosti nije simetricna."
    )

    return matrix


# =====================================================================
# BRZO EGZAKTNO RACUNANJE MASE KANDIDATA
# =====================================================================

def candidate_masses(
    matrix,
    combinations
):

    combinations = np.asarray(

        combinations,

        dtype=np.int64

    )

    batch, width = combinations.shape

    require(
        width == DRAW_SIZE,
        "Kandidat nema sedam brojeva."
    )

    total = np.zeros(
        batch,
        dtype=np.float64
    )

    squares = np.zeros_like(total)

    degrees = np.zeros(

        (DRAW_SIZE, batch),

        dtype=np.float64

    )

    for first, second in zip(
        LOCAL_I,
        LOCAL_J
    ):

        values = matrix[

            combinations[:, first],

            combinations[:, second]

        ]

        total += values

        squares += values * values

        degrees[first] += values

        degrees[second] += values

    degree_squares = np.einsum(

        "ij,ij->j",

        degrees,

        degrees

    )

    return 0.5 * (

        total * total +

        squares -

        degree_squares

    )


# =====================================================================
# DETEKCIJA ZABRANJENIH NIZOVA
# =====================================================================

def allowed_rows(
    combinations
):

    width = combinations.shape[1]

    allowed = np.ones(

        len(combinations),

        dtype=bool

    )

    for start in range(
        width - MAX_CONSECUTIVE
    ):

        difference = (

            combinations[
                :,
                start + MAX_CONSECUTIVE
            ]

            -

            combinations[
                :,
                start
            ]

        )

        allowed &= (
            difference != MAX_CONSECUTIVE
        )

    return allowed


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================
#
# Svaku sortiranu sedmorku jednoznacno delimo na:
#
#     tri manja broja
#     centralni broj
#     tri veca broja
#
# Za svaki centralni broj pravimo kartezijanski proizvod
# levih i desnih trojki.
#
# Svaka od C(39,7) sedmorki pojavljuje se tacno jednom.
#
# Obrada se radi u blokovima.
#
# Svi kandidati se ocenjuju egzaktno.
# Nema Beam Search.
# Nema slucajnog generisanja.
# Nema lokalnog maksimuma.
#
# =====================================================================

@dataclass
class MAPResult:

    combination: tuple

    mass: float

    total_candidates: int

    allowed_candidates: int


def make_triples(
    start,
    stop
):

    count = stop - start

    if count < 3:

        return np.empty(
            (0, 3),
            dtype=np.int16
        )

    iterator = itertools.combinations(
        range(start, stop),
        3
    )

    values = np.fromiter(

        itertools.chain.from_iterable(
            iterator
        ),

        dtype=np.int16,

        count=3 * math.comb(count, 3)

    )

    return values.reshape(-1, 3)


def exact_global_map(
    matrix,
    batch_size=MAP_BATCH_SIZE
):

    width = matrix.shape[0]

    require(
        matrix.shape == (width, width),
        "Neispravna kvadratna matrica."
    )

    require(
        width >= DRAW_SIZE,
        "Nedovoljno brojeva za MAP."
    )

    best_mass = -math.inf

    best_combination = None

    total_candidates = 0

    allowed_candidates = 0

    for pivot in range(
        3,
        width - 3
    ):

        left = make_triples(

            0,

            pivot

        )

        right = make_triples(

            pivot + 1,

            width

        )

        left_count = len(left)

        right_count = len(right)

        total = left_count * right_count

        if total == 0:

            continue

        for start in range(
            0,
            total,
            batch_size
        ):

            stop = min(
                start + batch_size,
                total
            )

            indices = np.arange(

                start,

                stop,

                dtype=np.int64

            )

            left_indices = (
                indices // right_count
            )

            right_indices = (
                indices % right_count
            )

            candidates = np.empty(

                (len(indices), DRAW_SIZE),

                dtype=np.int16

            )

            candidates[:, :3] = left[
                left_indices
            ]

            candidates[:, 3] = pivot

            candidates[:, 4:] = right[
                right_indices
            ]

            total_candidates += len(candidates)

            allowed = allowed_rows(
                candidates
            )

            candidates = candidates[allowed]

            allowed_candidates += len(
                candidates
            )

            if len(candidates) == 0:

                continue

            masses = candidate_masses(

                matrix,

                candidates

            )

            require(
                np.all(np.isfinite(masses)),
                "Neispravna vrednost MAP kandidata."
            )

            require(
                np.all(masses > 0.0),
                "MAP kandidat ima nepozitivnu masu."
            )

            local_best = int(
                np.argmax(masses)
            )

            local_mass = float(
                masses[local_best]
            )

            local_combination = tuple(

                int(value) + 1

                for value in candidates[
                    local_best
                ]

            )

            if (

                local_mass > best_mass

                or

                (

                    local_mass == best_mass

                    and

                    (

                        best_combination is None

                        or

                        local_combination < best_combination

                    )

                )

            ):

                best_mass = local_mass

                best_combination = (
                    local_combination
                )

    expected = math.comb(
        width,
        DRAW_SIZE
    )

    require(
        total_candidates == expected,
        "Globalna pretraga nije obuhvatila sve kombinacije."
    )

    require(
        best_combination is not None,
        "Nema dozvoljenog MAP kandidata."
    )

    return MAPResult(

        combination=best_combination,

        mass=best_mass,

        total_candidates=total_candidates,

        allowed_candidates=allowed_candidates

    )


# =====================================================================
# DIREKTNA PROVERA 105 INTERAKCIJA
# =====================================================================

def direct_combination_mass(
    matrix,
    zero_based_combination
):

    result = 0.0

    for a, b, c, d in itertools.combinations(

        zero_based_combination,

        4

    ):

        result += (

            matrix[a, b] * matrix[c, d] +

            matrix[a, c] * matrix[b, d] +

            matrix[a, d] * matrix[b, c]

        )

    return float(result)


# =====================================================================
# NEXT PREDIKCIJA
# =====================================================================

@dataclass
class NextPrediction:

    combination: tuple

    mass: float

    partition: float

    probability: float

    pair_values: np.ndarray

    witness: np.ndarray

    total_candidates: int

    allowed_candidates: int


def predict_next(
    model,
    next_context
):

    pair_values = active_pair_values(

        model.activity,

        next_context

    )

    witness = active_pair_values(

        model.witness,

        next_context

    )

    require(
        pair_values.shape == (N_PAIRS,),
        "NEXT nema 741 aktivnost para."
    )

    matrix = pair_activity_matrix(
        pair_values
    )

    partition = float(

        exact_partition_function(

            pair_values

        )[0]

    )

    result = exact_global_map(
        matrix
    )

    validate_combination(
        result.combination
    )

    zero_based = tuple(

        value - 1

        for value in result.combination

    )

    direct_mass = direct_combination_mass(

        matrix,

        zero_based

    )

    require(
        math.isclose(
            result.mass,
            direct_mass,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10
        ),
        "MAP masa se ne slaze sa 105 direktnih interakcija."
    )

    probability = (
        direct_mass /
        partition
    )

    require(
        0.0 < probability <= 1.0,
        "NEXT verovatnoca izvan intervala."
    )

    return NextPrediction(

        combination=result.combination,

        mass=direct_mass,

        partition=partition,

        probability=probability,

        pair_values=pair_values.copy(),

        witness=witness.copy(),

        total_candidates=result.total_candidates,

        allowed_candidates=result.allowed_candidates

    )


# =====================================================================
# INTERNA PROVERA BELL STANJA
# =====================================================================

def check_bell_state():

    circuit = QuantumCircuit(2)

    circuit.h(0)

    circuit.cx(0, 1)

    state = Statevector.from_instruction(
        circuit
    )

    expected = np.array(

        [
            1.0 / math.sqrt(2.0),
            0.0,
            0.0,
            1.0 / math.sqrt(2.0)
        ],

        dtype=np.complex128

    )

    require(
        np.allclose(
            state.data,
            expected,
            atol=1.0e-12,
            rtol=0.0
        ),
        "Qiskit nije pripremio Bellovo stanje."
    )


# =====================================================================
# STANDARDNA CHSH PROVERA
# =====================================================================

def check_standard_chsh():

    alice = (

        0.0,

        math.pi / 2.0

    )

    bob = (

        math.pi / 4.0,

        -math.pi / 4.0

    )

    correlations = []

    for a, b in (

        (0, 0),

        (0, 1),

        (1, 0),

        (1, 1)

    ):

        circuit = QuantumCircuit(2)

        circuit.h(0)

        circuit.cx(0, 1)

        circuit.ry(
            -alice[a],
            0
        )

        circuit.ry(
            -bob[b],
            1
        )

        amplitudes = np.asarray(

            Statevector.from_instruction(
                circuit
            ).data,

            dtype=np.complex128

        )

        born = np.abs(amplitudes) ** 2

        correlation = (

            born[0] +

            born[3] -

            born[1] -

            born[2]

        )

        correlations.append(
            float(correlation)
        )

    witness = (

        correlations[0] +

        correlations[1] +

        correlations[2] -

        correlations[3]

    )

    expected = 2.0 * math.sqrt(2.0)

    require(
        abs(witness - expected) < 1.0e-10,
        "Standardna CHSH provera ne dostize 2*sqrt(2)."
    )


# =====================================================================
# PROVERA VEKTORIZOVANIH QISKIT AMPLITUDA
# =====================================================================

def check_quantum_interpolation(quantum):

    angles = np.array(

        [
            -1.30,
            -0.57,
            0.00,
            0.19,
            0.73,
            1.11,
            1.85,
            2.44,
            math.pi
        ],

        dtype=np.float64

    )

    correlations = quantum.bell_correlations(
        angles
    )

    for index, theta in enumerate(angles):

        for setting, (
            alice,
            bob
        ) in enumerate(quantum.settings):

            amplitude = quantum.direct_amplitudes(

                theta,

                alice,

                bob,

                preparation="bell"

            )

            born = np.abs(amplitude) ** 2

            direct = (

                born[0] +

                born[3] -

                born[1] -

                born[2]

            )

            require(
                abs(
                    direct -
                    correlations[index, setting]
                ) < 1.0e-10,
                "Vektorizovana amplituda se ne slaze sa Qiskit kolom."
            )

    witness = quantum.witness(
        correlations
    )

    expected = (

        2.5 * np.cos(angles) -

        (math.sqrt(3.0) / 2.0) *
        np.sin(angles)

    )

    require(
        np.allclose(
            witness,
            expected,
            atol=1.0e-10,
            rtol=0.0
        ),
        "CHSH geometrija mernih uglova nije ispravna."
    )


# =====================================================================
# PROVERA DEKOHERENCIJE
# =====================================================================

def check_dephasing(quantum):

    angles = np.linspace(

        -math.pi,

        math.pi,

        101

    )

    bell, _ = quantum.evaluate(

        angles,

        coherent=True

    )

    dephased, _ = quantum.evaluate(

        angles,

        coherent=False

    )

    require(
        np.max(np.abs(bell)) >
        2.0 + 1.0e-6,
        "Bellova konstrukcija nema ocekivano CHSH narusavanje."
    )

    require(
        np.max(np.abs(dephased)) <=
        2.0 + 1.0e-10,
        "Dekoherentno stanje prelazi klasicnu CHSH granicu."
    )

    require(
        not np.allclose(
            bell,
            dephased
        ),
        "Uklanjanje koherencije nije promenilo korelacije."
    )


# =====================================================================
# PROVERA ISTORIJSKE HRONOLOGIJE
# =====================================================================

def check_history_causality():

    encoded = np.zeros(

        (24, N_NUMBERS),

        dtype=np.uint8

    )

    for row in range(len(encoded)):

        positions = (

            np.arange(DRAW_SIZE) +

            3 * row

        ) % N_NUMBERS

        encoded[row, positions] = 1

    original = build_pair_contexts(
        encoded
    )

    changed = encoded.copy()

    changed[12:] = np.roll(

        changed[12:],

        shift=4,

        axis=1

    )

    modified = build_pair_contexts(
        changed
    )

    require(
        np.array_equal(
            original[:12],
            modified[:12]
        ),
        "Buduci rezultat ulazi u ranije kontekste."
    )

    counts = (

        encoded[:, PAIR_I] +

        encoded[:, PAIR_J]

    )

    require(
        np.array_equal(
            original[1:] // 3,
            counts[1:]
        ),
        "Neispravan prvi vremenski kontekst."
    )

    require(
        np.array_equal(
            original[1:] % 3,
            counts[:-1]
        ),
        "Neispravan drugi vremenski kontekst."
    )


# =====================================================================
# PROVERA NORMALIZACIJE I GLOBALNOG MAKSIMUMA
# =====================================================================

def check_partition_and_map():

    width = 11

    left, right = np.triu_indices(
        width,
        k=1
    )

    matrix = np.zeros(

        (width, width),

        dtype=np.float64

    )

    for i, j in zip(left, right):

        value = (

            0.25 +

            0.031 * (i + 1) +

            0.017 * (j + 1) +

            0.013 * ((i + 2) * (j + 3) % 11)

        )

        if i < 5 and j < 5:

            value += 3.0

        matrix[i, j] = value

        matrix[j, i] = value

    all_edges = matrix[left, right]

    full_mass = float(

        disjoint_pair_mass(

            all_edges,

            width,

            left,

            right

        )[0]

    )

    exact_partition = (

        math.comb(
            width - 4,
            DRAW_SIZE - 4
        ) *

        full_mass

    )

    brute_partition = 0.0

    brute_best = -math.inf

    brute_combination = None

    for combination in itertools.combinations(

        range(width),

        DRAW_SIZE

    ):

        direct = direct_combination_mass(

            matrix,

            combination

        )

        array = np.asarray(

            combination,

            dtype=np.int64

        )[None, :]

        fast = float(

            candidate_masses(

                matrix,

                array

            )[0]

        )

        require(
            math.isclose(
                direct,
                fast,
                rel_tol=1.0e-11,
                abs_tol=1.0e-11
            ),
            "Direktna i algebarska masa se ne slazu."
        )

        brute_partition += direct

        one_based = tuple(

            value + 1

            for value in combination

        )

        if maximum_run(one_based) > MAX_CONSECUTIVE:

            continue

        if direct > brute_best:

            brute_best = direct

            brute_combination = one_based

    require(
        brute_combination is not None,
        "Kontrolna enumeracija nema maksimum."
    )

    require(
        math.isclose(
            brute_partition,
            exact_partition,
            rel_tol=1.0e-11,
            abs_tol=1.0e-9
        ),
        "Egzaktna normalizacija se ne slaze sa enumeracijom."
    )

    result = exact_global_map(

        matrix,

        batch_size=17

    )

    require(
        math.isclose(
            result.mass,
            brute_best,
            rel_tol=1.0e-11,
            abs_tol=1.0e-10
        ),
        "Globalni MAP se ne slaze sa enumeracijom."
    )

    require(
        result.total_candidates ==
        math.comb(width, DRAW_SIZE),
        "Neispravan broj kontrolnih kandidata."
    )


# =====================================================================
# PROVERA GRANICNOG SLUCAJA JEDNAKIH AKTIVNOSTI
# =====================================================================

def check_equal_activities():

    equal_edges = np.ones(

        N_PAIRS,

        dtype=np.float64

    )

    partition = float(

        exact_partition_function(

            equal_edges

        )[0]

    )

    expected = (

        math.comb(
            N_NUMBERS,
            DRAW_SIZE
        ) *

        N_INTERACTIONS

    )

    require(
        abs(partition - expected) < 1.0e-6,
        "Neispravna normalizacija jednakih aktivnosti."
    )

    local_edges = np.ones(

        N_DRAW_PAIRS,

        dtype=np.float64

    )

    mass = float(

        disjoint_pair_mass(

            local_edges,

            DRAW_SIZE,

            LOCAL_I,

            LOCAL_J

        )[0]

    )

    require(
        abs(mass - N_INTERACTIONS) < 1.0e-12,
        "Sedmorka nema tacno 105 interakcija."
    )


def run_internal_checks(quantum):

    check_bell_state()

    check_standard_chsh()

    check_quantum_interpolation(
        quantum
    )

    check_dephasing(
        quantum
    )

    check_history_causality()

    check_partition_and_map()

    check_equal_activities()


# =====================================================================
# REZULTAT JEDNOG CSV FAJLA
# =====================================================================

@dataclass
class DatasetResult:

    path: Path

    validation_nll: float

    test_nll: float

    dephased_test_nll: float

    prediction: NextPrediction

    data_signature: str

    model_signature: str


# =====================================================================
# OBRADA JEDNOG CSV FAJLA
# =====================================================================

def process_dataset(
    path,
    quantum
):

    print()

    print(path.name, flush=True)

    draws = load_csv(path)

    encoded = encode_draws(draws)

    pair_targets_all = encode_pairs(
        encoded
    )

    pair_indices_all = draw_pair_indices(
        draws
    )

    all_contexts = build_pair_contexts(
        encoded
    )

    # -------------------------------------------------------------
    # Poravnanje istorijskih prelaza
    # -------------------------------------------------------------
    #
    # contexts[t] koristi do sada poznate podatke.
    #
    # pair_targets[t] predstavlja stvarno naredno kolo.
    #
    # Poslednji kontekst koristi se samo za NEXT.
    #
    # -------------------------------------------------------------

    contexts = all_contexts[:-1]

    next_context = all_contexts[-1]

    pair_targets = pair_targets_all[1:]

    target_indices = pair_indices_all[1:]

    n = len(contexts)

    require(
        n == len(draws) - 1,
        "Nisu obuhvaceni svi istorijski prelazi."
    )

    train_end = int(

        n * TRAIN_FRACTION

    )

    validation_end = int(

        n *

        (
            TRAIN_FRACTION +
            VALIDATION_FRACTION
        )

    )

    require(
        0 < train_end < validation_end < n,
        "Neispravna hronoloska podela."
    )

    # =============================================================
    # 1. VALIDACIJA
    # =============================================================

    (
        configuration,

        validation_nll,

        validation_scores

    ) = select_configuration(

        contexts[:train_end],

        pair_targets[:train_end],

        contexts[train_end:validation_end],

        target_indices[train_end:validation_end],

        quantum

    )

    print(

        f"VALIDACIJA | NLL {validation_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 2. NEZAVISNI HRONOLOSKI TEST
    # =============================================================

    test_statistics = fit_pair_statistics(

        contexts[:validation_end],

        pair_targets[:validation_end]

    )

    test_model = build_model(

        test_statistics,

        configuration,

        quantum

    )

    test_nll = score_model(

        test_model,

        contexts[validation_end:],

        target_indices[validation_end:],

        coherent=True

    )

    dephased_test_nll = score_model(

        test_model,

        contexts[validation_end:],

        target_indices[validation_end:],

        coherent=False

    )

    print(

        f"TEST       | NLL {test_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 3. ZAVRSNO UCENJE
    # =============================================================
    #
    # Svi raspolozivi istorijski prelazi ucestvuju u zavrsnom
    # ucenju uslovnih statistika i mernih uglova.
    #
    # Validacioni parametri ostaju fiksirani.
    #
    # =============================================================

    final_statistics = fit_pair_statistics(

        contexts,

        pair_targets

    )

    final_model = build_model(

        final_statistics,

        configuration,

        quantum

    )

    # =============================================================
    # 4. NEXT
    # =============================================================

    prediction = predict_next(

        final_model,

        next_context

    )

    print(

        "NEXT       | " +

        format_combination(
            prediction.combination
        ),

        flush=True

    )

    # =============================================================
    # DETALJNA DIJAGNOSTIKA
    # =============================================================

    if DETAILS:

        print()

        print(
            f"Istorijska kola: {len(draws)}"
        )

        print(
            f"Istorijski prelazi: {n}"
        )

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: {validation_end - train_end}"
        )

        print(
            f"Test: {n - validation_end}"
        )

        print(
            f"Broj parova: {N_PAIRS}"
        )

        print(
            f"Broj konteksta: {N_CONTEXTS}"
        )

        print(
            f"Broj naucenih uglova: "
            f"{final_model.angles.size}"
        )

        print(
            f"Pair strength: "
            f"{configuration.pair_strength:.3f}"
        )

        print(
            f"Context strength: "
            f"{configuration.context_strength:.3f}"
        )

        print(
            f"Angular gain: "
            f"{configuration.angular_gain:.6f}"
        )

        print(
            f"Bell TEST NLL: "
            f"{test_nll:.10f}"
        )

        print(
            f"Dephased TEST NLL: "
            f"{dephased_test_nll:.10f}"
        )

        print(
            f"Razlika NLL: "
            f"{dephased_test_nll - test_nll:+.10f}"
        )

        print(
            f"NEXT min CHSH: "
            f"{prediction.witness.min():.10f}"
        )

        print(
            f"NEXT max CHSH: "
            f"{prediction.witness.max():.10f}"
        )

        print(
            f"NEXT parovi sa |S| > 2: "
            f"{np.count_nonzero(np.abs(prediction.witness) > 2.0)}"
        )

        print(
            f"NEXT masa: "
            f"{prediction.mass:.12f}"
        )

        print(
            f"NEXT normalizacija: "
            f"{prediction.partition:.12f}"
        )

        print(
            f"NEXT P: "
            f"{prediction.probability:.14e}"
        )

        print(
            f"Pregledane kombinacije: "
            f"{prediction.total_candidates}"
        )

        print(
            f"Dozvoljene kombinacije: "
            f"{prediction.allowed_candidates}"
        )

        print()

        print("VALIDACIONI PARAMETRI")

        for candidate, score in validation_scores:

            print(

                f"P={candidate.pair_strength:7.1f} | "

                f"C={candidate.context_strength:7.1f} | "

                f"A={candidate.angular_gain:.3f} | "

                f"NLL={score:.10f}"

            )

        print()

        print("NEXT CHSH PAROVI")

        for first, second in itertools.combinations(

            prediction.combination,

            2

        ):

            index = PAIR_LOOKUP[

                first - 1,

                second - 1

            ]

            context = int(
                next_context[index]
            )

            angle = float(

                final_model.angles[
                    index,
                    context
                ]

            )

            witness = float(

                prediction.witness[index]

            )

            activity = float(

                prediction.pair_values[index]

            )

            print(

                f"{first:02d}-{second:02d} | "

                f"C={context} | "

                f"Theta={angle:.8f} | "

                f"S={witness:+.8f} | "

                f"A={activity:.8f}"

            )

    data_signature = make_signature(

        encoded

    )

    model_signature = make_signature(

        final_model.angles,

        final_model.activity,

        next_context,

        prediction.pair_values

    )

    return DatasetResult(

        path=path,

        validation_nll=validation_nll,

        test_nll=test_nll,

        dephased_test_nll=dephased_test_nll,

        prediction=prediction,

        data_signature=data_signature,

        model_signature=model_signature

    )


# =====================================================================
# PROVERA ISTIH NEXT KOMBINACIJA
# =====================================================================

def verify_duplicate_predictions(results):

    for first, second in itertools.combinations(

        results,

        2

    ):

        a = first.prediction

        b = second.prediction

        if a.combination != b.combination:

            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if first.data_signature == second.data_signature:

            print(
                "Upozorenje: identicni ulazni podaci."
            )

            continue

        if first.model_signature == second.model_signature:

            print(
                "Upozorenje: razliciti ulazi daju identican model."
            )

            continue

        first_span = float(
            np.ptp(a.pair_values)
        )

        second_span = float(
            np.ptp(b.pair_values)
        )

        if (
            first_span < 1.0e-12 or
            second_span < 1.0e-12
        ):

            print(
                "Upozorenje: degenerisana aktivnost parova."
            )

            continue

        first_matrix = pair_activity_matrix(
            a.pair_values
        )

        second_matrix = pair_activity_matrix(
            b.pair_values
        )

        selected = tuple(

            value - 1

            for value in a.combination

        )

        first_mass = direct_combination_mass(

            first_matrix,

            selected

        )

        second_mass = direct_combination_mass(

            second_matrix,

            selected

        )

        require(
            math.isclose(
                first_mass,
                a.mass,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10
            ),
            "Pogresna masa prvog NEXT rezultata."
        )

        require(
            math.isclose(
                second_mass,
                b.mass,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10
            ),
            "Pogresna masa drugog NEXT rezultata."
        )

        normalized_a = (

            a.pair_values /

            a.pair_values.sum()

        )

        normalized_b = (

            b.pair_values /

            b.pair_values.sum()

        )

        if np.allclose(

            normalized_a,

            normalized_b,

            atol=1.0e-13,

            rtol=1.0e-10

        ):

            print(
                "Upozorenje: prakticno iste relativne aktivnosti parova."
            )

        else:

            print(
                "Razliciti CHSH modeli daju isti MAP maksimum."
            )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum CHSH Inequality V1")

    print("Bell State | Four Measurement Correlations")

    print("741 Adaptive Pair Angles | 105 Pair Interactions")

    print("Exact Partition Function | Exact Global MAP")

    print(LINE, flush=True)

    quantum = QuantumCHSH()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks(
            quantum
        )

    results = []

    for path in FILES:

        result = process_dataset(

            path,

            quantum

        )

        results.append(result)

    verify_duplicate_predictions(
        results
    )

    print()

    print(LINE)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum CHSH Inequality V1
Bell State | Four Measurement Correlations
741 Adaptive Pair Angles | 105 Pair Interactions
Exact Partition Function | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54793379
TEST       | NLL 16.54770126
NEXT       | 08 11 22 23 26 33 37

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54890277
TEST       | NLL 16.54769397
NEXT       | 08 25 26 33 34 35 38

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54828571
TEST       | NLL 16.54653159
NEXT       | 02 04 18 26 29 34 36

==================================================================
"""



"""
IBM Quantum koristi kvantno spregnute parove, četiri korelacije i različite merne baze.

Za NEXT:
- Analizu svih 741 parova brojeva.
- Učenje uglova merenja iz istorijskih prelaza.
- Qiskit Bellova stanja i četiri CHSH korelacije za svaki par.
- Uključivanje kvantnih korelacija u zajedničku raspodelu sedmorke.
- Egzaktan izbor kombinacije preko svih 21 međusobnih parova izabrane sedmorke.
Posebno proveravam doprinos kvantne spregnutosti predikciji. 

Kršenje CHSH nejednakosti u simulatoru samo po sebi ne dokazuje prediktivnu vrednost za loto. 
Normalizacija raspodele tako da svih 21 parova utiče na ocenu sedmorke.
Za svaku sedmorku model sabira 105 proizvoda ocena dva para koja nemaju zajednički broj. 
Tako svih 21 parova učestvuje u rezultatu. 
Na testu poredim Bellovo stanje sa istim mernim uglovima posle uklanjanja koherencije.


Koristim CHSH konstrukciju sa četiri merne korelacije. 
- 741 par brojeva sa zasebno naučenim uglovima.
- Qiskit Bellovo stanje sa dva kubita.
- Četiri merne korelacije za svaki par i istorijski kontekst.
- Zajednička raspodela sedmorke preko 105 interakcija disjunktnih parova.
- Egzaktna normalizacija i globalni MAP.
- Kontrolni test sa uklonjenom kvantnom koherencijom.
Qiskit amplitude neposredno učestvuju u izračunavanju prediktivne raspodele. 
Klasični deo obavlja statističko učenje uglova, validaciju i egzaktno dekodiranje.

Matematički sam pregledao konstrukciju CHSH korelacija, normalizaciju preko disjunktnih parova i pokrivenost svih 15.380.937 kombinacija. 
Ugrađene provere pokreću se pre obrade CSV fajlova.


Hibridni Quantum + klasični model.
	                    
Kvantni deo:  Bellovo stanje, amplitude, četiri CHSH korelacije 
Klasični deo: Statističko učenje uglova, MAP 
"""
