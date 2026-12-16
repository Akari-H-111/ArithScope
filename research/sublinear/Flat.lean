import Shifts

namespace Canonical
open PrimeStep Unified
open Grid.CRTCode (order Z)
open Digit Finset
noncomputable section
variable (N : ℕ) [NeZero N] (m n : ℕ)
variable (hp : N.Coprime (m+2)) (orders : Finset ℕ)

def enabled (d a : ℕ) := decide (d * (m+2)^a ∈ orders)

def flat (s : ℕ) (x : ZMod (N * (m+2)^n) → ℤ) (u : Site (Z (base N))) (d a t : ℕ) : ZMod ((m+2)^s) :=
  if a ≤ n ∧ enabled m orders d a = true then
    ↑(shift m n (filteredCore m n (order (base N) (place N)) d (input N m n hp x) u) a t)
  else 0

theorem flat_equiv [Fintype (Sites m n)] (s : ℕ) (x y : ZMod (N * (m+2)^n) → ℤ) :
    flat N m n hp orders s x = flat N m n hp orders s y ↔
    bank N m n hp (enabled m orders) s x = bank N m n hp (enabled m orders) s y := by
  rw [rows]
  simp only [shifts]
  constructor
  · intro h u d a ha hon t
    have he := congrFun (congrFun (congrFun (congrFun h u) d) a) t
    simpa only [flat,if_pos (And.intro ha hon)] using he
  · intro h
    funext u d a t
    by_cases hv : a ≤ n ∧ enabled m orders d a = true
    · simpa only [flat,if_pos hv] using h u d a hv.1 hv.2 t
    simp only [flat,if_neg hv]

theorem flat_smith (s : ℕ) :
    let _ := enumeration m n
    Nat.card (Set.range (flat N m n hp orders s)) =
      (m+2) ^ exponent N m n (enabled m orders) s := by
  intro
  rw [same_range_size _ _ (flat_equiv N m n hp orders s), smith]

#print axioms flat_smith
end
end Canonical
