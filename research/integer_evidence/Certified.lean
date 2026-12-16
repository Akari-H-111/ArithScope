import Bank
import SharpRecovery
open Finset ArithScope.Recovery
namespace ArithScope.Fixed
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 12000

abbrev Site := Fin 240
abbrev Order := Fin 16
def A (j : Order) (i : Site) : ℝ := entry j (point i)
def F (i : Site) := Real.exp (-(arg (point i) : ℝ) / 1920)
def b (j : Order) : ℝ := (coeff.getD j.val 0 : ℝ) / B
def lower : ℝ := (L : ℝ) / H
def upper : ℝ := (R : ℝ) / H

theorem positive (i : Site) : 0 < F i := Real.exp_pos _

theorem mean_formula (i : Site) :
    F i = Real.exp ((∑ j, A j i / 120) / 16 - 1) := by
  have h := all_good i
  simp only [good, Bool.and_eq_true, decide_eq_true_eq] at h
  have ht : 0 ≤ 1920 - ∑ j, entry j (point i) := sub_nonneg.mpr h.1.1.1
  unfold F arg A
  rw [← Int.cast_natCast (R := ℝ), Int.toNat_of_nonneg ht]
  push_cast
  simp only [div_eq_mul_inv, ← sum_mul]
  congr 1
  ring

theorem primal : Fits A F upper := by
  refine ⟨b, fun i => ?_⟩
  have h := all_good i
  simp only [good, Bool.and_eq_true, decide_eq_true_eq] at h
  have eq : mixture A b i = ((raw (point i)).toNat : ℝ) / B := by
    rw [← Int.cast_natCast (R := ℝ), Int.toNat_of_nonneg h.1.1.2]
    unfold mixture A b raw
    push_cast
    simp only [div_eq_mul_inv, sum_mul]
    exact sum_congr rfl fun j _ => by ring
  have hl : ((H:ℝ)-R) * high i * B ≤ H * (scale:ℝ) * (raw (point i)).toNat := by
    rw [← Nat.cast_sub (by unfold H R; norm_num : R ≤ H)]
    exact_mod_cast h.1.2
  have hu : (H:ℝ) * scale * (raw (point i)).toNat ≤ (H + (R:ℝ)) * low i * B := by
    exact_mod_cast h.2
  have bounds : (low i : ℝ) ≤ scale * F i ∧ (scale:ℝ) * F i ≤ high i := enclose _
  have hs := spos
  have hh : 0 < (H:ℝ) := by unfold H; norm_num
  have hb : 0 < (B:ℝ) := by unfold B; norm_num
  have hf := positive i
  have hd : 0 ≤ (H:ℝ) - R := by unfold H R; norm_num
  have l := (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left bounds.2 hd) hb.le).trans hl
  have u := hu.trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left bounds.1 (by positivity : 0 ≤ (H:ℝ)+R)) hb.le)
  rw [eq, upper, abs_le]
  constructor
  · field_simp
    apply le_of_mul_le_mul_left _ hs
    linarith only [l]
  · field_simp
    apply le_of_mul_le_mul_left _ hs
    linarith only [u]

def plus (x : Site → ℝ) := x 3 * 2 + x 5 + x 239 * 2
def minus (x : Site → ℝ) := x 36 + x 92 + x 132 + x 133 + x 140

theorem orthogonal (c : Order → ℝ) : plus (mixture A c) = minus (mixture A c) := by
  have h (j : Order) : plus (A j) = minus (A j) := by
    unfold plus minus A
    exact_mod_cast cancel j
  unfold plus minus mixture
  simp only [sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  have hj := congrArg (fun z => c j * z) (h j)
  unfold plus minus at hj
  linarith only [hj]

theorem certified_gap : (1-lower) * plus F ≥ (1+lower) * minus F := by
  have h (i : Site) : (low i : ℝ) ≤ scale * F i ∧ (scale:ℝ) * F i ≤ high i := enclose _
  have p : plus (fun i => (low i:ℝ)) ≤ scale * plus F := by
    unfold plus
    linarith only [(h 3).1, (h 5).1, (h 239).1]
  have n : (scale:ℝ) * minus F ≤ minus (fun i => (high i:ℝ)) := by
    unfold minus
    linarith only [(h 36).2, (h 92).2, (h 132).2, (h 133).2, (h 140).2]
  have g : ((H:ℝ)-L) * plus (fun i => (low i:ℝ)) ≥
      ((H:ℝ)+L) * minus (fun i => (high i:ℝ)) := by
    unfold plus minus
    rw [← Nat.cast_sub (by unfold H L; norm_num : L ≤ H)]
    have hg := (Nat.cast_le (α := ℝ)).mpr gap
    push_cast at hg
    exact hg
  have g' := (mul_le_mul_of_nonneg_left n (by positivity : 0 ≤ (H:ℝ)+L)).trans
    (g.trans (mul_le_mul_of_nonneg_left p (by unfold H L; norm_num : 0 ≤ (H:ℝ)-L)))
  have hh : 0 < (H:ℝ) := by unfold H; norm_num
  unfold lower
  field_simp
  apply le_of_mul_le_mul_left _ spos
  linarith only [g']

theorem obstruction {r : ℝ} (hr : Fits A F r) : lower ≤ r := by
  obtain ⟨c, hc⟩ := hr
  have lb (i : Site) : (1-r) * F i ≤ mixture A c i := by
    have l := (abs_le.mp (hc i)).1
    rwa [le_sub_iff_add_le, neg_add_eq_sub, le_div_iff₀ (positive i)] at l
  have ub (i : Site) : mixture A c i ≤ (1+r) * F i := by
    have u := (abs_le.mp (hc i)).2
    rwa [sub_le_iff_le_add, add_comm r, div_le_iff₀ (positive i)] at u
  have bound : (1-r)*plus F ≤ (1+r)*minus F := by
    have e := orthogonal c
    unfold plus minus at *
    linarith only [e, lb 3, lb 5, lb 239, ub 36, ub 92, ub 132, ub 133, ub 140]
  have p : 0 < plus F + minus F := by unfold plus minus F; positivity
  apply le_of_mul_le_mul_right _ p
  linarith only [bound, certified_gap]

theorem certified_minimax (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] [Nontrivial V] :
    ∃ e : ℝ, lower ≤ e ∧ e ≤ upper ∧ IsLeast {r | Fits A F r} e ∧
      IsLeast {r | Attainable A F V r} e ∧
      IsGreatest {r | r = 0 ∨ RatioValue A F r} e := by
  have hc : ∃ c : Order → ℝ, ∀ i, ∑ j, c j * A j i = 1 := by
    refine ⟨fun j => if j = 0 then 1/120 else 0, fun i => ?_⟩
    have one : A 0 i = 120 := by
      norm_num [A, entry, primitive, List.getD]
    simp [ite_mul, one]
  obtain ⟨e, _, _, _, _, _, opt, fit, dual⟩ := sharp_recovery V A F positive hc
  exact ⟨e, obstruction fit.1, fit.2 primal, fit, opt, ratio_maximum A F positive dual⟩

#print axioms mean_formula
#print axioms certified_minimax
end
end ArithScope.Fixed
