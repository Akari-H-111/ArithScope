import Certified
open Finset ArithScope.Recovery
namespace ArithScope.Fixed
set_option maxRecDepth 10000
set_option maxHeartbeats 3000000

theorem cover (d : ℕ) (h : d ∣ 720720) : ∃ i, point i = d := by
  have small : ∀ j : Fin 850, j.val ∣ 720720 →
      j.val ∈ classes ∧ 720720 / j.val ∈ classes := by decide +kernel
  have hm : d ∈ classes := by
    by_cases hd : d < 850
    · exact (small ⟨d, hd⟩ h).1
    have hq : 720720 / d < 850 := by
      apply (Nat.div_lt_iff_lt_mul (by omega : 0 < d)).mpr
      omega
    have hh := (small ⟨720720 / d, hq⟩ (Nat.div_dvd_of_dvd h)).2
    change 720720 / (720720 / d) ∈ classes at hh
    rwa [Nat.div_div_self h (by decide)] at hh
  obtain ⟨k,hk⟩ := List.mem_iff_getElem?.mp hm
  have ht := (List.getElem?_eq_some_iff.mp hk).choose
  refine ⟨⟨k, by rw [← classes_valid.1]; exact ht⟩, ?_⟩
  change classes.getD k 0 = d
  rw [List.getD_eq_getElem?_getD, hk]
  rfl

theorem project (t : ℕ) : ∃ i, (∀ j, entry j t = entry j (point i)) ∧ arg t = arg (point i) := by
  obtain ⟨i, hi⟩ := cover (Nat.gcd 720720 t) (Nat.gcd_dvd_left _ _)
  have eq (j : Order) : entry j t = entry j (point i) := by
    have hd : ∀ k : Order, k.val+1 ∣ 720720 := by decide +kernel
    unfold entry
    rw [hi, ← Nat.gcd_assoc, Nat.gcd_eq_left (hd j)]
  exact ⟨i, eq, by unfold arg; simp_rw [eq]⟩

noncomputable section

abbrev Bin := Order × Fin 16

def residue (j : Order) (t : ℕ) : Fin 16 :=
  ⟨t % (j.val+1), (Nat.mod_lt _ (Nat.succ_pos _)).trans_le j.isLt⟩

def row (a : Bin) (t : ℕ) : ℕ := if residue a.1 t = a.2 then 1 else 0
def mass (t : ℕ) := Real.exp (-(arg t : ℝ)/1920)

theorem equal_bins : ∀ a : Bin,
    row a 315316 * 2 + row a 505506 + row a 0 * 2 =
    row a 379380 + row a 519156 + row a 132210 + row a 453376 + row a 372736 := by
  decide +kernel

theorem bin_value (t : ℕ) (c : Order → ℝ) :
    (∑ a : Bin, (c a.1 * entry a.1 a.2.val) * row a t) = ∑ j, c j * entry j t := by
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro j _
  have eq : entry j (residue j t).val = entry j t := by
    unfold entry residue
    rw [Nat.gcd_comm _ (t % _), ← Nat.gcd_rec]
  simp [row, mul_ite, eq]

abbrev Pos := Fin 720720

def liftSite (i : Site) : Pos :=
  let x := if i = 3 then 315316 else if i = 5 then 505506 else if i = 36 then 379380
    else if i = 92 then 519156 else if i = 132 then 132210 else if i = 133 then 453376
    else if i = 140 then 372736 else point i
  ⟨x % 720720, Nat.mod_lt _ (by decide)⟩

theorem lift_arg : ∀ i, arg (liftSite i).val = arg (point i) := by decide +kernel

def hist (a : Bin) (t : Pos) : ℝ := row a t.val
def goal (t : Pos) := mass t.val

theorem feasible : Fits hist goal upper := by
  obtain ⟨c, hc⟩ := primal
  refine ⟨fun a => c a.1 * entry a.1 a.2.val, fun t => ?_⟩
  obtain ⟨i, hi, he⟩ := project t.val
  unfold goal mass mixture hist
  rw [bin_value, he]
  simp_rw [hi]
  exact hc i

theorem noBetter {r : ℝ} (hr : Fits hist goal r) : lower ≤ r := by
  obtain ⟨c,hc⟩ := hr
  let f := fun i => mixture hist c (liftSite i)
  have eq : plus f = minus f := by
    unfold plus minus f mixture
    simp only [sum_mul, ← sum_add_distrib]
    apply sum_congr rfl
    intro a _
    have h : plus (fun i => hist a (liftSite i)) = minus (fun i => hist a (liftSite i)) := by
      change (row a 315316 : ℝ)*2 + row a 505506 + row a 0 * 2 =
        row a 379380 + row a 519156 + row a 132210 + row a 453376 + row a 372736
      exact_mod_cast equal_bins a
    have h' := congrArg (fun z => c a * z) h
    unfold plus minus at h'
    linarith only [h']
  have close (i : Site) : |f i / F i - 1| ≤ r := by
    have h := hc (liftSite i)
    unfold goal mass at h
    rw [lift_arg] at h
    exact h
  have lb (i : Site) : (1-r)*F i ≤ f i := by
    have h := (abs_le.mp (close i)).1
    rwa [le_sub_iff_add_le, neg_add_eq_sub, le_div_iff₀ (positive i)] at h
  have ub (i : Site) : f i ≤ (1+r)*F i := by
    have h := (abs_le.mp (close i)).2
    rwa [sub_le_iff_le_add, add_comm r, div_le_iff₀ (positive i)] at h
  have bound : (1-r)*plus F ≤ (1+r)*minus F := by
    unfold plus minus at eq ⊢
    linarith only [eq, lb 3, lb 5, lb 239, ub 36, ub 92, ub 132, ub 133, ub 140]
  have p : 0 < plus F + minus F := by unfold plus minus F; positivity
  apply le_of_mul_le_mul_right _ p
  linarith only [bound, certified_gap]

theorem histogram_minimax (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] [Nontrivial V] :
    ∃ e : ℝ, lower ≤ e ∧ e ≤ upper ∧ IsLeast {r | Fits hist goal r} e ∧
      IsLeast {r | Attainable hist goal V r} e ∧
      IsGreatest {r | r = 0 ∨ RatioValue hist goal r} e := by
  have hc : ∃ c : Bin → ℝ, ∀ t, ∑ a, c a * hist a t = 1 := by
    refine ⟨fun a => if a = (0,0) then 1 else 0, fun t => ?_⟩
    rw [sum_eq_single_of_mem ((0,0) : Bin) (mem_univ _)]
    · simp [hist, row, residue, Fin.ext_iff]
      exact Nat.mod_one _
    · intro a _ h
      simp [h]
  have hp : ∀ t, 0 < goal t := fun _ => Real.exp_pos _
  obtain ⟨e, _, _, _, _, _, opt, fit, dual⟩ := sharp_recovery V hist goal hp hc
  exact ⟨e, noBetter fit.1, fit.2 feasible, fit, opt, ratio_maximum hist goal hp dual⟩

#print axioms histogram_minimax
end
end ArithScope.Fixed
