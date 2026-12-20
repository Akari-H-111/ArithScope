/-
Online softmax page updates and an amortized bound for causal speculative decoding.

Part 1. Exact online softmax over real scalar values `v` and real scores `s`.
  The shifted weighted sum with shift `m` is  Σ exp(s - m) * f.
  The numerator uses f = v; the mass uses f = 1.
  Concatenating two pages (lists, or two disjoint finite sets) gives the sum of the
  two separately shifted parts, each rescaled by exp(mᵢ - m) to a common shift m.
  The ratio numerator / mass does not depend on the shift.

Part 2. Amortized prefix payload.
  n initial KV rows, t emitted tokens, r verification rounds.
  If each round reads at most n + t historical rows, the total payload is ≤ r * (n + t).
  If t ≥ r * b, then b * total ≤ t * (n + t), so rows per token ≤ (n + t) / b.
-/
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination

namespace FreeDecode.Online

open Finset

/-! ## Part 1a: pages as lists of (value, score) -/

/-- Shifted weighted sum of a page: Σ exp(score - m) * f(row). -/
noncomputable def wsum (f : ℝ × ℝ → ℝ) (m : ℝ) (L : List (ℝ × ℝ)) : ℝ :=
  (L.map fun p => Real.exp (p.2 - m) * f p).sum

/-- Shifted numerator: Σ exp(s - m) * v. -/
noncomputable def num (m : ℝ) (L : List (ℝ × ℝ)) : ℝ := wsum Prod.fst m L

/-- Shifted mass: Σ exp(s - m). -/
noncomputable def mass (m : ℝ) (L : List (ℝ × ℝ)) : ℝ := wsum (fun _ => 1) m L

theorem wsum_eq (f : ℝ × ℝ → ℝ) (m : ℝ) (L : List (ℝ × ℝ)) :
    wsum f m L = Real.exp (-m) * (L.map fun p => Real.exp p.2 * f p).sum := by
  induction L with
  | nil => simp [wsum]
  | cons p L ih =>
    simp only [wsum, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, sub_eq_add_neg, Real.exp_add]
    ring

theorem exp_rescale (m₁ m : ℝ) : Real.exp (m₁ - m) * Real.exp (-m₁) = Real.exp (-m) := by
  rw [← Real.exp_add]
  congr 1
  ring

/-- Any shift can be moved to any other shift by one exponential factor. -/
theorem wsum_shift (f : ℝ × ℝ → ℝ) (m m' : ℝ) (L : List (ℝ × ℝ)) :
    wsum f m L = Real.exp (m' - m) * wsum f m' L := by
  rw [wsum_eq, wsum_eq, ← mul_assoc, exp_rescale]

/-- Page update: the concatenation at common shift `m` equals the two pages,
computed at their own shifts `m₁`, `m₂`, rescaled to `m`. -/
theorem wsum_append (f : ℝ × ℝ → ℝ) (m m₁ m₂ : ℝ) (L₁ L₂ : List (ℝ × ℝ)) :
    wsum f m (L₁ ++ L₂) =
      Real.exp (m₁ - m) * wsum f m₁ L₁ + Real.exp (m₂ - m) * wsum f m₂ L₂ := by
  rw [wsum_eq, wsum_eq, wsum_eq, List.map_append, List.sum_append]
  linear_combination
    (-(L₁.map fun p => Real.exp p.2 * f p).sum) * exp_rescale m₁ m
    + (-(L₂.map fun p => Real.exp p.2 * f p).sum) * exp_rescale m₂ m

theorem num_append (m m₁ m₂ : ℝ) (L₁ L₂ : List (ℝ × ℝ)) :
    num m (L₁ ++ L₂) = Real.exp (m₁ - m) * num m₁ L₁ + Real.exp (m₂ - m) * num m₂ L₂ :=
  wsum_append _ m m₁ m₂ L₁ L₂

theorem mass_append (m m₁ m₂ : ℝ) (L₁ L₂ : List (ℝ × ℝ)) :
    mass m (L₁ ++ L₂) = Real.exp (m₁ - m) * mass m₁ L₁ + Real.exp (m₂ - m) * mass m₂ L₂ :=
  wsum_append _ m m₁ m₂ L₁ L₂

/-- The usual online-softmax choice: the common shift is the larger running maximum. -/
theorem page_update_max (m₁ m₂ : ℝ) (L₁ L₂ : List (ℝ × ℝ)) :
    num (max m₁ m₂) (L₁ ++ L₂) =
        Real.exp (m₁ - max m₁ m₂) * num m₁ L₁ + Real.exp (m₂ - max m₁ m₂) * num m₂ L₂ ∧
    mass (max m₁ m₂) (L₁ ++ L₂) =
        Real.exp (m₁ - max m₁ m₂) * mass m₁ L₁ + Real.exp (m₂ - max m₁ m₂) * mass m₂ L₂ :=
  ⟨num_append _ _ _ _ _, mass_append _ _ _ _ _⟩

/-- The ratio numerator / mass is the same for every shift (also when the mass is 0). -/
theorem ratio_shift_invariant (m m' : ℝ) (L : List (ℝ × ℝ)) :
    num m L / mass m L = num m' L / mass m' L := by
  simp only [num, mass]
  rw [wsum_eq, wsum_eq, wsum_eq _ m', wsum_eq _ m',
    mul_div_mul_left _ _ (Real.exp_ne_zero _), mul_div_mul_left _ _ (Real.exp_ne_zero _)]

/-! ## Part 1b: pages as disjoint finite sets of row indices -/

/-- Shifted weighted sum over a finite set of rows with values `f` and scores `s`. -/
noncomputable def fsum {ι : Type*} (f s : ι → ℝ) (m : ℝ) (S : Finset ι) : ℝ :=
  ∑ i ∈ S, Real.exp (s i - m) * f i

theorem fsum_eq {ι : Type*} (f s : ι → ℝ) (m : ℝ) (S : Finset ι) :
    fsum f s m S = Real.exp (-m) * ∑ i ∈ S, Real.exp (s i) * f i := by
  rw [fsum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sub_eq_add_neg, Real.exp_add]
  ring

theorem fsum_union {ι : Type*} [DecidableEq ι] (f s : ι → ℝ) (m m₁ m₂ : ℝ)
    (S₁ S₂ : Finset ι) (h : Disjoint S₁ S₂) :
    fsum f s m (S₁ ∪ S₂) =
      Real.exp (m₁ - m) * fsum f s m₁ S₁ + Real.exp (m₂ - m) * fsum f s m₂ S₂ := by
  rw [fsum_eq, fsum_eq, fsum_eq, Finset.sum_union h]
  linear_combination
    (-(∑ i ∈ S₁, Real.exp (s i) * f i)) * exp_rescale m₁ m
    + (-(∑ i ∈ S₂, Real.exp (s i) * f i)) * exp_rescale m₂ m

/-- Numerator (f = v) and mass (f = 1) of a disjoint union, rescaled to a common shift. -/
theorem page_update_finset {ι : Type*} [DecidableEq ι] (v s : ι → ℝ) (m m₁ m₂ : ℝ)
    (S₁ S₂ : Finset ι) (h : Disjoint S₁ S₂) :
    fsum v s m (S₁ ∪ S₂) =
        Real.exp (m₁ - m) * fsum v s m₁ S₁ + Real.exp (m₂ - m) * fsum v s m₂ S₂ ∧
    fsum (fun _ => 1) s m (S₁ ∪ S₂) =
        Real.exp (m₁ - m) * fsum (fun _ => 1) s m₁ S₁
          + Real.exp (m₂ - m) * fsum (fun _ => 1) s m₂ S₂ :=
  ⟨fsum_union _ _ _ _ _ _ _ h, fsum_union _ _ _ _ _ _ _ h⟩

theorem fsum_ratio_shift_invariant {ι : Type*} (v s : ι → ℝ) (m m' : ℝ) (S : Finset ι) :
    fsum v s m S / fsum (fun _ => 1) s m S = fsum v s m' S / fsum (fun _ => 1) s m' S := by
  rw [fsum_eq, fsum_eq, fsum_eq _ _ m', fsum_eq _ _ m',
    mul_div_mul_left _ _ (Real.exp_ne_zero _), mul_div_mul_left _ _ (Real.exp_ne_zero _)]

/-! ## Part 2: amortized prefix payload -/

/-- With at most `n + t` historical rows per round, `r` rounds read at most `r * (n + t)`. -/
theorem total_payload_le (n t r : ℕ) (payload : Fin r → ℕ)
    (hp : ∀ i, payload i ≤ n + t) : ∑ i, payload i ≤ r * (n + t) := by
  calc ∑ i, payload i ≤ ∑ _i : Fin r, (n + t) := Finset.sum_le_sum fun i _ => hp i
    _ = r * (n + t) := by simp

/-- If at least `b` tokens are emitted per round on average (`r * b ≤ t`), then
`b * total ≤ t * (n + t)`. -/
theorem amortized_payload (n t r b : ℕ) (payload : Fin r → ℕ)
    (hp : ∀ i, payload i ≤ n + t) (hb : r * b ≤ t) :
    b * ∑ i, payload i ≤ t * (n + t) := by
  calc b * ∑ i, payload i ≤ b * (r * (n + t)) :=
        Nat.mul_le_mul_left _ (total_payload_le n t r payload hp)
    _ = (r * b) * (n + t) := by ring
    _ ≤ t * (n + t) := Nat.mul_le_mul_right _ hb

/-- Rows read per emitted token are at most `(n + t) / b`. -/
theorem rows_per_token_le (n t r b : ℕ) (payload : Fin r → ℕ)
    (hp : ∀ i, payload i ≤ n + t) (hb : r * b ≤ t) (hb0 : 0 < b) (ht0 : 0 < t) :
    ((∑ i, payload i : ℕ) : ℝ) / t ≤ ((n + t : ℕ) : ℝ) / b := by
  have h := amortized_payload n t r b payload hp hb
  have h' : ((b * ∑ i, payload i : ℕ) : ℝ) ≤ ((t * (n + t) : ℕ) : ℝ) := by exact_mod_cast h
  have hbR : (0 : ℝ) < b := by exact_mod_cast hb0
  have htR : (0 : ℝ) < t := by exact_mod_cast ht0
  rw [div_le_div_iff₀ htR hbR]
  push_cast at h' ⊢
  nlinarith [h']

end FreeDecode.Online

#print axioms FreeDecode.Online.page_update_max
#print axioms FreeDecode.Online.ratio_shift_invariant
#print axioms FreeDecode.Online.page_update_finset
#print axioms FreeDecode.Online.fsum_ratio_shift_invariant
#print axioms FreeDecode.Online.amortized_payload
#print axioms FreeDecode.Online.rows_per_token_le
