import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace RankBound
open Finset
variable {I : Type} [Fintype I]

def staircase (r cut : I → ℕ) (drop : I → ℝ) (i : I) :=
  ∑ j, if r i ≤ cut j then drop j else 0

def lower (cut stop : I → ℕ) (drop : I → ℝ) (i : I) :=
  ∑ j, if stop i ≤ cut j then drop j else 0

theorem mass (r cut stop : I → ℕ) (drop : I → ℝ) (δ : ℝ)
    (hd : ∀ j, 0 ≤ drop j)
    (cover : ∀ j, (1-δ) * ((univ.filter fun i => r i ≤ cut j).card : ℝ) ≤
      ((univ.filter fun i => stop i ≤ cut j).card : ℝ)) :
    (1-δ) * ∑ i, staircase r cut drop i ≤ ∑ i, lower cut stop drop i := by
  unfold staircase lower
  rw [sum_comm, sum_comm (f := fun i j => if stop i ≤ cut j then drop j else 0), mul_sum]
  apply sum_le_sum
  intro j _
  rw [← sum_filter, ← sum_filter, sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right (cover j) (hd j)

theorem shrink {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (w a : I → ℝ) (v : I → V) (δ : ℝ)
    (h : ∀ i, 0 ≤ a i ∧ a i ≤ w i)
    (hv : ∀ i, ‖v i‖ ≤ 1)
    (hz : 0 < ∑ i, w i) (ha : 0 < ∑ i, a i)
    (budget : (1-δ) * ∑ i, w i ≤ ∑ i, a i) :
    ‖(∑ i, w i)⁻¹ • (∑ i, w i • v i) -
      (1-δ) • ((∑ i, a i)⁻¹ • ∑ i, a i • v i)‖ ≤ δ := by
  let z := ∑ i, w i
  let b := ∑ i, a i
  let c := (1-δ) * z / b
  have hc : c ≤ 1 := (div_le_one ha).mpr budget
  have cb : c * b = (1-δ)*z := div_mul_cancel₀ _ ha.ne'
  let t := fun i => w i - c * a i
  have ht : ∀ i, 0 ≤ t i := fun i => sub_nonneg.mpr
    ((mul_le_of_le_one_left (h i).1 hc).trans (h i).2)
  have total : ∑ i, t i = z * δ := by
    unfold t
    rw [sum_sub_distrib, ← mul_sum]
    change z - c*b = _
    rw [cb]
    ring
  have bound : ‖∑ i, t i • v i‖ ≤ z*δ := by
    refine (norm_sum_le _ _).trans (le_trans ?_ total.le)
    apply sum_le_sum
    intro i _
    rw [norm_smul, Real.norm_of_nonneg (ht i)]
    exact mul_le_of_le_one_right (ht i) (hv i)
  apply le_of_mul_le_mul_left _ hz
  rw [← Real.norm_of_nonneg hz.le, ← norm_smul, Real.norm_of_nonneg hz.le, smul_sub,
    smul_inv_smul₀ hz.ne', ← mul_smul, ← mul_smul]
  have eq : z * (1-δ) * b⁻¹ = c := by rw [mul_comm z, ← div_eq_mul_inv]
  change ‖(∑ i, w i • v i) - (z * (1-δ) * b⁻¹) • (∑ i, a i • v i)‖ ≤ z*δ
  rw [eq, smul_sum, ← sum_sub_distrib]
  simp_rw [← mul_smul, ← sub_smul]
  exact bound

theorem readout {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (w a : I → ℝ) (v : I → V) (δ U : ℝ)
    (h : ∀ i, 0 ≤ a i ∧ a i ≤ w i)
    (hv : ∀ i, ‖v i‖ ≤ 1)
    (hz : 0 < ∑ i, w i) (ha : 0 < ∑ i, a i)
    (hu : ∑ i, w i ≤ U) (budget : (1-δ) * U ≤ ∑ i, a i) :
    ‖(∑ i, w i)⁻¹ • (∑ i, w i • v i) - U⁻¹ • (∑ i, a i • v i)‖ ≤ δ := by
  have up := lt_of_lt_of_le hz hu
  let b := ∑ i, a i
  have eb : 1 - (1 - b / U) = b / U := by ring
  have hbudget : (1 - (1-b/U)) * (∑ i, w i) ≤ b := by
    rw [eb]
    exact (mul_le_mul_of_nonneg_left hu (div_nonneg ha.le up.le)).trans_eq
      (div_mul_cancel₀ _ up.ne')
  have result := shrink w a v (1-b/U) h hv hz ha hbudget
  have es : b/U * b⁻¹ = U⁻¹ := by
    rw [div_eq_mul_inv, mul_comm b, mul_assoc, mul_inv_cancel₀ ha.ne',mul_one]
  change ‖_ - (1-(1-b/U)) • (b⁻¹ • _)‖ ≤ _ at result
  rw [eb, ← mul_smul, es] at result
  have m : 1-δ ≤ b/U := (le_div_iff₀ up).mpr budget
  exact result.trans (by linarith)

theorem bucket (a b k : ℕ) (d : ℕ) (hd : 1 < d) (ha : a ≤ k)
    (hb : k < b) (step : b ≤ a + max 1 (a / (d-1))) :
    k = a ∨ (d-1)*b ≤ d*a := by
  by_cases h : k = a
  · exact Or.inl h
  right
  have hg : 1 ≤ a / (d-1) := by omega
  rw [max_eq_right hg] at step
  have div := Nat.mul_div_le a (d-1)
  have hm := Nat.mul_le_mul_left (d-1) step
  rw [Nat.mul_add] at hm
  have eq : (d-1)*a + a = d*a := by rw [← Nat.succ_mul, show (d-1).succ = d by omega]
  omega

theorem covered (a b d : ℕ) (hd : 1 < d)
    (h : a = b ∨ a+1 < b ∧ b ≤ a + max 1 (a / (d-1))) :
    (1 - 1 / (d:ℝ)) * b ≤ a := by
  have pos : 0 < (d:ℝ) := by exact_mod_cast (show 0 < d by omega)
  have nh : (d-1)*b ≤ d*a := by
    rcases h with h | ⟨h1,h2⟩
    · rw [h]; exact Nat.mul_le_mul_right b (Nat.sub_le d 1)
    exact (bucket a b (a+1) d hd (by omega) h1 h2).resolve_left (by omega)
  have rh : ((d:ℝ)-1)*b ≤ d*(a:ℝ) := by
    have hcast := (Nat.cast_le (α := ℝ)).mpr nh
    rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_sub (by omega : 1 ≤ d), Nat.cast_one] at hcast
    exact hcast
  rw [sub_mul,one_mul,div_mul_eq_mul_div,one_mul,sub_le_comm,le_div_iff₀ pos]
  linarith only [rh]

theorem rank_certificate {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (start cut stop : I → ℕ) (drop w : I → ℝ) (v : I → V)
    (d : ℕ) (hd : 1 < d) (hj : ∀ j, 0 ≤ drop j)
    (hr : ∀ j, let a := (univ.filter fun i => stop i ≤ cut j).card
               let b := (univ.filter fun i => start i ≤ cut j).card
               a = b ∨ a+1 < b ∧ b ≤ a + max 1 (a / (d-1)))
    (hw : ∀ i, lower cut stop drop i ≤ w i ∧ w i ≤ staircase start cut drop i)
    (hv : ∀ i, ‖v i‖ ≤ 1) (ha : 0 < ∑ i, lower cut stop drop i) :
    ‖(∑ i, w i)⁻¹ • (∑ i, w i • v i) -
      (∑ i, staircase start cut drop i)⁻¹ • (∑ i, lower cut stop drop i • v i)‖ ≤ 1 / (d:ℝ) := by
  have hl (i : I) : 0 ≤ lower cut stop drop i := by
    unfold lower
    apply sum_nonneg
    intro j _
    split <;> first | exact hj j | exact le_rfl
  exact readout w _ v _ _ (fun i => ⟨hl i,(hw i).1⟩) hv
    (lt_of_lt_of_le ha (sum_le_sum fun i _ => (hw i).1)) ha
    (sum_le_sum fun i _ => (hw i).2) (mass start cut stop drop _ hj (fun j => covered _ _ d hd (hr j)))

#print axioms mass
#print axioms readout
#print axioms bucket
#print axioms rank_certificate
end RankBound
