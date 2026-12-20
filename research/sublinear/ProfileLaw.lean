import Canonical
import AllRows
import Mathlib.Data.Nat.Log

namespace Canonical
open PrimeStep Unified Finset
open Grid.CRTCode (order)
noncomputable section

variable (N : ℕ) [NeZero N] (m n : ℕ) [Fintype (Sites m n)]
variable (hp : N.Coprime (m+2)) (levels : ℕ → ℕ → Bool)

def term (b s : ℕ) (w : ℤ) := if w = 0 then 0 else s - Nat.log b w.natAbs

def exponent (s : ℕ) :=
  ∑ d ∈ N.divisors, d.totient * ∑ i, term (m+2) s (weights m (levels d) n i)

def multiplicity (k : ℕ) :=
  ∑ d ∈ N.divisors, d.totient *
    ∑ i, if weights m (levels d) n i = radix m ^ k then 1 else 0

theorem power_term (s v : ℕ) : term (m+2) s (radix m ^ v) = s - v := by
  have h : 1 < m+2 := by omega
  have eq : radix m = ((m+2 : ℕ) : ℤ) := by simp [radix]
  rw [eq, ← Nat.cast_pow]
  have nz : ((↑((m+2)^v : ℕ)) : ℤ) ≠ 0 := by exact_mod_cast (pow_ne_zero v (by omega : m+2 ≠ 0))
  rw [term, if_neg nz, Int.natAbs_natCast,Nat.log_pow h]

def bank := cyclic (base N) (place N) N (all N) (prod N) (separate N) m n hp levels

theorem smith (s : ℕ) :
    Nat.card (Set.range (bank N m n hp levels s)) =
    (m+2) ^ exponent N m n levels s := by
  obtain ⟨v,hv,hc⟩ := arithmetic_smith (base N) (place N) N (all N) (prod N) (separate N)
    m n hp levels s
  rw [bank,hc]
  congr 1
  apply sum_congr rfl
  intro d _
  congr 1
  apply sum_congr rfl
  intro i _
  rcases hv d i with ⟨h,e⟩ | h
  · simp [h,e,term]
  · rw [h,power_term]

def input := histogram m n (chart (base N) (place N) N (all N) (prod N) (separate N)) (hp.pow_right n)

theorem rows (s : ℕ) (x y : ZMod (N * (m+2)^n) → ℤ) :
    bank N m n hp levels s x = bank N m n hp levels s y ↔
    ∀ a d, Cyclic.full m (levels d) ((m+2)^s) n
      (filteredCore m n (order (base N) (place N)) d (input N m n hp x) a)
      (filteredCore m n (order (base N) (place N)) d (input N m n hp y) a) :=
  all_rows m n _ levels _ (input N m n hp x) (input N m n hp y)

omit [NeZero N] in
theorem recover (k : ℕ) :
    exponent N m n levels (k+1) + exponent N m n levels (k-1) =
    2 * exponent N m n levels k + multiplicity N m n levels k := by
  unfold exponent multiplicity
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro d _
  rw [← mul_add, mul_left_comm, ← mul_add, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  congr 1
  apply sum_congr rfl
  intro i _
  rcases Profile.power m (levels d) n i with h | ⟨v,h⟩
  · have nz : radix m ^ k ≠ 0 := pow_ne_zero _ (by unfold radix; omega)
    simp [h,term,Ne.symm nz]
  · have he : radix m ^ v = radix m ^ k ↔ v = k :=
      (pow_right_strictMono₀ (show 1 < radix m by unfold radix; omega)).injective.eq_iff
    rw [h,power_term,power_term,power_term,if_congr he rfl rfl]
    split <;> omega

#print axioms smith
#print axioms rows
#print axioms recover
end
end Canonical
