import Flat
import Mathlib.NumberTheory.ArithmeticFunction.Moebius

namespace Canonical
open Unified Digit PrimeStep Finset
open Grid.CRTCode (Z expand order)
noncomputable section
variable (N : ℕ) [NeZero N]

def c (d x y : ℕ) : ℤ :=
  ∑ z ∈ d.divisorsAntidiagonal, ArithmeticFunction.moebius z.1 *
    (if x % z.2 = y % z.2 then (z.2 : ℤ) else 0)

theorem inversion (d : ℕ) (hd : d ∣ N) (x y : ℕ) :
    core (order (base N) (place N)) d (expand (base N) (place N) x)
      (expand (base N) (place N) y) = c d x y := by
  let f := fun k => (core (order (base N) (place N)) k (expand (base N) (place N) x)
    (expand (base N) (place N) y) : ℤ)
  let g := fun k : ℕ => if x % k = y % k then (k : ℤ) else 0
  have h := ArithmeticFunction.sum_eq_iff_sum_mul_moebius_eq_on (f := f) (g := g)
    {k | k ∣ N} (fun _ _ h hk => dvd_trans h hk)
  have ok : ∀ k > 0, k ∣ N → (∑ i ∈ k.divisors, f i) = g k := by
    intro k hk hkn
    have mem := Nat.mem_divisors.mpr ⟨hkn, NeZero.ne N⟩
    exact ramanujan _ _ _ hk (separate N k mem) (prod N k mem) x y
  simpa only [Int.cast_id,c,f,g] using (h.mp ok d (Nat.pos_of_dvd_of_pos hd (NeZero.pos N)) hd).symm

abbrev Point (b : ℕ) := Site (Z (base b))
def residue (u : Point N) := ((chart (base N) (place N) N (all N) (prod N) (separate N)).symm u).val

theorem coefficient (d : ℕ) (u v : Point N) :
    (core (order (base N) (place N)) d u v : ℤ) =
      if d ∣ N then c d (residue N u) (residue N v) else 0 := by
  split
  · rename_i h
    have eq (a : Point N) : expand (base N) (place N) (residue N a) = a :=
      (chart (base N) (place N) N (all N) (prod N) (separate N)).apply_symm_apply a
    rw [← inversion N d h,eq,eq]
  · rename_i h
    apply sum_eq_zero
    intro a _
    apply if_neg
    intro he
    apply h
    rw [← he]
    exact lcm_dvd (fun j _ => all N j)

variable (m n : ℕ) (hp : N.Coprime (m+2)) (orders : Finset ℕ)

def convolution (s : ℕ) (x : ZMod (N * (m+2)^n) → ℤ) (u : Point N) (d a t : ℕ) : ZMod ((m+2)^s) :=
  if a ≤ n ∧ d * (m+2)^a ∈ orders then
    ↑(shift m n (fun i => ∑ v : Point N,
      (if d ∣ N then c d (residue N u) (residue N v) else 0) * input N m n hp x v i) a t)
  else 0

theorem ramanujan_smith (s : ℕ) :
    let _ := enumeration m n
    Nat.card (Set.range (convolution N m n hp orders s)) =
      (m+2) ^ exponent N m n (enabled m orders) s := by
  have eq : convolution N m n hp orders s = flat N m n hp orders s := by
    funext x u d a t
    simp only [convolution, flat, enabled, decide_eq_true_eq]
    unfold filteredCore
    simp only [coefficient]
  rw [eq]
  exact flat_smith N m n hp orders s

#print axioms inversion
#print axioms ramanujan_smith
end
end Canonical
