import Cores
open Finset Digit Grid Grid.CRTCode
namespace Unified
noncomputable section
open scoped Classical

variable {D : Type} [Fintype D] [DecidableEq D] (p q : D → ℕ) [∀ i, NeZero (p i)]
variable {R : Type} [CommRing R]

def cutoff (s : Finset D) (i : D) := if i ∈ s then Mode.full else Mode.off

omit [∀ i, NeZero (p i)] in
theorem accepts (s : Finset D) (x : Site (Z p)) :
    matchesBand (cutoff s) x ↔ supp x ⊆ s := by
  constructor
  · intro h i hm
    by_contra hn
    have t := h i
    exact (mem_filter.mp hm).2 (by simpa [cutoff,hn] using t)
  · intro h i
    by_cases hi : i ∈ s
    · simp [cutoff,hi]
    · have hx : x i = 0 := by
        by_contra nz
        exact hi (h (mem_filter.mpr ⟨mem_univ _,nz⟩))
      simp [cutoff,hi,hx]

theorem cutoff_eval (s : Finset D) (x y : Site (Z p)) :
    (∏ i, (kernel (cutoff s i) (x i) (y i) : R)) =
      if mask s x = mask s y then ↑(∏ i ∈ s, p i) else 0 := by
  by_cases h : mask s x = mask s y
  · rw [if_pos h, Nat.cast_prod]
    symm
    calc
      _ = ∏ i, (if i ∈ s then (p i : R) else 1) := by rw [← prod_filter]; simp
      _ = _ := by
        apply prod_congr rfl
        intro i _
        by_cases hi : i ∈ s
        · have he : x i = y i := by simpa [mask,hi] using congrFun h i
          simp [kernel,cutoff,hi,he,ZMod.card]
        · simp [kernel,cutoff,hi]
  · rw [if_neg h]
    obtain ⟨i, hi⟩ := Function.ne_iff.mp h
    apply prod_eq_zero (mem_univ i)
    by_cases hm : i ∈ s
    · have he : x i ≠ y i := by simpa [mask,hm] using hi
      simp [kernel,cutoff,hm,he]
    · simp [mask,hm] at hi

theorem select_dvd (m : ℕ) (sz : ∏ i ∈ digits p q m, p i = m) (x y : Site (Z p)) :
    (∑ a : Site (Z p), if order p q a ∣ m then (Digit.P x a * Digit.Q a y : R) else 0) =
      if mask (digits p q m) x = mask (digits p q m) y then ↑m else 0 := by
  have h := band (R := R) (cutoff (digits p q m)) x y
  simp_rw [gate, accepts, subset_iff_dvd, ite_mul, one_mul, zero_mul] at h
  rwa [cutoff_eval,sz] at h

theorem ramanujan (m : ℕ) (hm : 0 < m)
    (sep : Separates p q m) (sz : ∏ i ∈ digits p q m, p i = m) (x y : ℕ) :
    (∑ d ∈ m.divisors, (core (order p q) d (expand p q x) (expand p q y) : R)) =
    if x % m = y % m then ↑m else 0 := by
  have h : mask (digits p q m) (expand p q x) = mask (digits p q m) (expand p q y) ↔
      x % m = y % m := by
    rw [← code_same p q m sep sz, code_natural _ _ _ _ _ _ hm,code_natural _ _ _ _ _ _ hm, Fin.ext_iff]
  unfold core
  rw [sum_comm]
  simp only [sum_ite_eq, Nat.mem_divisors, ne_eq, hm.ne', not_false_eq_true, and_true]
  rw [select_dvd p q m sz, if_congr h rfl rfl]

theorem labels (m : ℕ) (sz : ∏ i ∈ digits p q m, p i = m) :
    (univ.filter fun a : Site (Z p) => order p q a ∣ m).card = m := by
  have h := sum_congr (s₁ := univ) rfl
    (fun x _ => select_dvd (R := ℤ) p q m sz x x)
  rw [sum_comm] at h
  simp only [if_true, sum_const, card_univ, nsmul_eq_mul] at h
  have e (a : Site (Z p)) : (∑ x : Site (Z p), if order p q a ∣ m then
      (Digit.P x a * Digit.Q a x : ℤ) else 0) =
      if order p q a ∣ m then (Fintype.card (Site (Z p)) : ℤ) else 0 := by
    split
    · rename_i ha
      simp only [mul_comm (Digit.P _ _ : ℤ)]
      simpa using qp (R := ℤ) a a
    · rename_i ha; simp
  simp_rw [e] at h
  rw [← sum_filter, sum_const, nsmul_eq_mul, mul_comm] at h
  have hn : (Fintype.card (Site (Z p)) : ℤ) ≠ 0 := by exact_mod_cast (Fintype.card_pos_iff.mpr ⟨(0 : Site (Z p))⟩).ne'
  exact_mod_cast mul_left_cancel₀ hn h

end
end Unified
