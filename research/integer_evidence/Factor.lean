import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators

/-!
# Integer factorizations for causal evidence

Exploratory proof. Lean 4.33.1 checks exact integers on the local Apple M2 CPU.
The proofs require no GPU computation, so we use no Colab runtime.
-/

namespace ArithScope.IntegerEvidence

open Finset

/-- The two ends of edge ℓ contribute with opposite signs. -/
def edge (i ℓ : ℕ) : ℤ :=
  (if i = ℓ then 1 else 0) - (if i = ℓ + 1 then 1 else 0)

def weight (p j ℓ : ℕ) : ℤ :=
  (p : ℤ) * (if j ≤ ℓ then 1 else 0) - (ℓ + 1 : ℤ)

/-- The path identity holds for every radix, including composite radices. -/
theorem path_pairing {p i j : ℕ} (hp : 2 ≤ p) (hi : i < p) (hj : j < p) :
    ∑ ℓ ∈ range (p - 1), edge i ℓ * weight p j ℓ =
      (p : ℤ) * (if i = j then 1 else 0) - 1 := by
  cases i with
  | zero =>
    have h : 0 < p - 1 := by omega
    simp [edge, ite_mul, sum_ite_eq, h, weight, eq_comm (a := 0) (b := j)]
  | succ k =>
    have hk : k < p - 1 := by omega
    simp only [edge, Nat.add_right_cancel_iff, sub_mul,
      ite_mul, one_mul, zero_mul, sum_sub_distrib, sum_ite_eq, mem_range, hk, if_true]
    unfold weight
    split_ifs <;> simp only [mul_one, mul_zero] <;> omega

#print axioms path_pairing

/-- A power p^a. The algebra below does not need primality. -/
structure Power where
  p : ℕ
  a : ℕ
  hp : 2 ≤ p
  ha : 1 ≤ a

namespace Power

variable (d : Power)

def width : ℕ := d.p ^ (d.a - 1)

def low (x : ℕ) : Fin d.width :=
  ⟨x % d.width, Nat.mod_lt _ (Nat.pow_pos (by have := d.hp; omega))⟩

def high (x : ℕ) : ℕ := x / d.width % d.p

abbrev Coord := Fin d.width × Fin (d.p - 1)

def key (x : ℕ) (c : d.Coord) : ℤ :=
  if d.low x = c.1 then edge (d.high x) c.2 else 0

def query (y : ℕ) (c : d.Coord) : ℤ :=
  if d.low y = c.1 then (d.width : ℤ) * weight d.p (d.high y) c.2 else 0

theorem power_pairing (x y : ℕ) :
    ∑ c : d.Coord, d.key x c * d.query y c =
      (d.p : ℤ) ^ (d.a - 1) * (if d.low x = d.low y then 1 else 0) *
        ((d.p : ℤ) * (if d.high x = d.high y then 1 else 0) - 1) := by
  have pos : 0 < d.p := by have := d.hp; omega
  have h := path_pairing d.hp (Nat.mod_lt (x / d.width) pos) (Nat.mod_lt (y / d.width) pos)
  change (∑ ℓ ∈ range (d.p - 1), edge (d.high x) ℓ * weight d.p (d.high y) ℓ) = _ at h
  rw [Fintype.sum_prod_type]
  rw [sum_eq_single_of_mem (d.low x) (mem_univ _)]
  swap
  · intro b _ hb
    simp [key, Ne.symm hb]
  simp only [key, if_true]
  by_cases he : d.low x = d.low y
  · simp only [query, if_pos he, if_pos he.symm, mul_one]
    simp_rw [mul_left_comm (edge _ _) (d.width : ℤ)]
    rw [← mul_sum, Fin.sum_univ_eq_sum_range
      (fun ℓ => edge (d.high x) ℓ * weight d.p (d.high y) ℓ), h]
    rw [show (d.width : ℤ) = (d.p : ℤ) ^ (d.a - 1) from Nat.cast_pow _ _]
    rfl
  · simp [query, he, Ne.symm he]

#print axioms power_pairing


theorem residue_iff (x y : ℕ) :
    x % (d.p ^ d.a) = y % (d.p ^ d.a) ↔ d.low x = d.low y ∧ d.high x = d.high y := by
  have hpow : d.p ^ d.a = d.width * d.p := by
    unfold width
    rw [← pow_succ, Nat.sub_add_cancel d.ha]
  rw [hpow, Fin.ext_iff]
  change _ ↔ x % d.width = y % d.width ∧ x / d.width % d.p = y / d.width % d.p
  rw [← Nat.mod_mul_right_mod x d.width d.p, ← Nat.mod_mul_right_mod y d.width d.p,
    ← Nat.mod_mul_right_div_self, ← Nat.mod_mul_right_div_self]
  constructor
  · intro h
    rw [h]
    exact ⟨rfl, rfl⟩
  · rintro ⟨hl, hh⟩
    have h := Nat.div_add_mod (x % (d.width * d.p)) d.width
    rw [hh, hl, Nat.div_add_mod] at h
    exact h.symm


/-- The difference of the two scaled residue tests at consecutive powers. -/
def kernel (x y : ℕ) : ℤ :=
  (d.p : ℤ) ^ d.a * (if x % (d.p ^ d.a) = y % (d.p ^ d.a) then 1 else 0) -
    (d.width : ℤ) * (if x % d.width = y % d.width then 1 else 0)

theorem residue_pairing (x y : ℕ) :
    ∑ c : d.Coord, d.key x c * d.query y c = d.kernel x y := by
  have hpow : (d.p : ℤ) ^ d.a = (d.width : ℤ) * d.p := by
    unfold width
    rw [Nat.cast_pow, ← pow_succ, Nat.sub_add_cancel d.ha]
  rw [power_pairing, kernel, hpow, if_congr (d.residue_iff x y) rfl rfl]
  have hl : x % d.width = y % d.width ↔ d.low x = d.low y := by
    rw [Fin.ext_iff]
    rfl
  rw [if_congr hl rfl rfl, show (d.width : ℤ) = (d.p : ℤ) ^ (d.a - 1) from Nat.cast_pow _ _]
  by_cases h : d.low x = d.low y
  · simp only [h, if_true, true_and, mul_one, mul_sub, mul_assoc]
  · simp [h]

end Power

open Power

variable {ι : Type} [Fintype ι] [DecidableEq ι]

theorem tensor_pairing (D : ι → Power) (x y : ℕ) :
    ∑ c : (r : ι) → (D r).Coord,
      (∏ r, (D r).key x (c r)) * (∏ r, (D r).query y (c r)) =
      ∏ r, (D r).kernel x y := by
  simp_rw [← prod_mul_distrib, ← Power.residue_pairing]
  exact (Fintype.prod_sum (fun r (c : (D r).Coord) =>
    (D r).key x c * (D r).query y c)).symm

#print axioms Power.residue_iff
#print axioms Power.residue_pairing
#print axioms tensor_pairing


section Streaming

variable {Token Position C : Type} [DecidableEq Token] [Fintype C]

/-- Each token has its own accumulator. Step n adds the key at index n. -/
def state (E : Position → C → ℤ) (tok : ℕ → Token) (pos : ℕ → Position) :
    ℕ → Token → C → ℤ
  | 0, _, _ => 0
  | n + 1, t, c => state E tok pos n t c + if tok n = t then E (pos n) c else 0

/-- The first n updates give the direct sum over all matching tokens in that prefix. -/
theorem prefix_pairing (Q E : Position → C → ℤ) (K : Position → Position → ℤ)
    (pair : ∀ x y, ∑ c, Q x c * E y c = K x y)
    (tok : ℕ → Token) (pos : ℕ → Position) (t : Token) (x : Position) (n : ℕ) :
    ∑ c, Q x c * state E tok pos n t c =
      ∑ j ∈ range n, if tok j = t then K x (pos j) else 0 := by
  induction n with
  | zero => simp [state]
  | succ n ih =>
    simp only [state, mul_add, sum_add_distrib, ih, sum_range_succ]
    by_cases h : tok n = t <;> simp [h, pair]

/-- Causality uses the token index. Positions can repeat or occur in any order. -/
theorem causal_stream (Q E : Position → C → ℤ) (K : Position → Position → ℤ)
    (pair : ∀ x y, ∑ c, Q x c * E y c = K x y)
    (tok : ℕ → Token) (pos : ℕ → Position) (t : Token) (i : ℕ) :
    ∑ c, Q (pos i) c * state E tok pos (i + 1) t c =
      ∑ j ∈ range (i + 1), if tok j = t then K (pos i) (pos j) else 0 :=
  prefix_pairing Q E K pair tok pos t (pos i) (i + 1)

#print axioms prefix_pairing
#print axioms causal_stream

end Streaming

/-- The product of the residue kernels admits this exact per-token update. -/
theorem tensor_stream {Token : Type} [DecidableEq Token] (D : ι → Power)
    (tok : ℕ → Token) (pos : ℕ → ℕ) (t : Token) (i : ℕ) :
    ∑ c : (r : ι) → (D r).Coord,
      (∏ r, (D r).query (pos i) (c r)) *
        state (fun y (u : (r : ι) → (D r).Coord) => ∏ r, (D r).key y (u r))
          tok pos (i + 1) t c =
      ∑ j ∈ range (i + 1), if tok j = t then ∏ r, (D r).kernel (pos i) (pos j) else 0 := by
  have flipped (x y : ℕ) :
      ∑ c : (r : ι) → (D r).Coord,
        (∏ r, (D r).query x (c r)) * (∏ r, (D r).key y (c r)) =
        ∏ r, (D r).kernel x y := by
    simp_rw [mul_comm (∏ r, (D r).query x _)]
    rw [tensor_pairing]
    apply Finset.prod_congr rfl
    intro r _
    simp only [Power.kernel, eq_comm]
  exact causal_stream (C := (r : ι) → (D r).Coord)
    (fun x c => ∏ r, (D r).query x (c r))
    (fun y c => ∏ r, (D r).key y (c r))
    (fun x y => ∏ r, (D r).kernel x y) flipped tok pos t i

#print axioms tensor_stream

end ArithScope.IntegerEvidence
