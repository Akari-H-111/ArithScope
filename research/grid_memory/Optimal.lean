import Writes
open Finset
namespace Grid
noncomputable section
variable {D : Type} [Fintype D] [DecidableEq D]
variable {X : D → Type} [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)] [∀ i, Fintype (X i)]

def cell (s : Finset D) (x y : Point X) : ℝ := if mask s y = x then 1 else 0

omit [∀ i, Fintype (X i)] in
theorem within (s : Finset D) (x z : Point X) (h : coeff z (cell s x) ≠ 0) :
    supp x ⊆ supp z ∧ supp z ⊆ s := by
  constructor
  · obtain ⟨t, _, ht⟩ := exists_ne_zero_of_sum_ne_zero h
    have he := right_ne_zero_of_mul ht
    have eq : mask s (patch (supp z) (mask t z) 0) = x := by
      by_contra ne; exact he (if_neg ne)
    intro j hj
    by_contra hn
    have hh := congrFun eq j
    have hz : z j = 0 := by simpa [supp] using hn
    have hx : x j ≠ 0 := by simpa [supp] using hj
    simp [mask, patch, hz, supp, Ne.symm hx] at hh
  · intro i hi
    by_contra hs
    apply h
    apply vanish _ _ _ _ i hi
    intro a b hab
    have eq : mask s a = mask s b := by
      funext j
      by_cases hj : j = i
      · subst j; simp [mask, hs]
      · simp [mask, hab _ hj]
    simp [cell, eq]

omit [∀ i, Fintype (X i)] in
theorem on_level (s : Finset D) (x z : Point X) (hx : supp x ⊆ s)
    (hz : supp x = supp z) :
    coeff z (cell s x) = if z = x then (-1:ℝ)^(supp x).card else 0 := by
  unfold coeff box
  rw [sum_eq_single_of_mem (supp z) (mem_powerset.mpr Subset.rfl)]
  · have eq : mask s (patch (supp z) (mask (supp z) z) 0) = z := by
      funext j
      by_cases hj : j ∈ supp z
      · have hs := hx (hz.symm ▸ hj)
        simp [patch, mask, hs, hj]
      · have hn : z j = 0 := by simpa [supp] using hj
        simp [patch, mask, supp, hn]
    simp [cell, eq, hz, mul_ite]
  · intro t ht hn
    obtain ⟨j,hj,hjt⟩ := exists_of_ssubset (Finset.ssubset_iff_subset_ne.mpr ⟨mem_powerset.mp ht,hn⟩)
    have ne : mask s (patch (supp z) (mask t z) 0) ≠ x := by
      intro eq
      have hx' : j ∈ supp x := hz.symm ▸ hj
      have nz : x j ≠ 0 := by simpa [supp] using hx'
      exact nz (by simpa [mask, patch, hj, hjt] using (congrFun eq j).symm)
    simp [cell, ne]

theorem cost_cell (s : Finset D) (x : Point X) (hx : supp x ⊆ s) :
    (active (cell s x)).card = (zeros X s).card := by
  apply le_antisymm
  · apply card_le_card_of_surjOn (patch s x)
    intro y hy
    have e : mask s y = x := by simpa [active, cell] using hy
    refine ⟨mask sᶜ y, mem_filter.mpr ⟨mem_univ _, ?_⟩, ?_⟩
    · funext j; by_cases hj : j ∈ s <;> simp [mask,hj]
    · rw [← e]; funext j; by_cases hj : j ∈ s <;> simp [patch,mask,hj]
  · apply card_le_card_of_surjOn (mask sᶜ)
    intro y hy
    have e : mask s y = 0 := (mem_filter.mp hy).2
    refine ⟨patch s x y, mem_filter.mpr ⟨mem_univ _, ?_⟩, ?_⟩
    · have eq : mask s (patch s x y) = x := by
        funext j
        by_cases hj : j ∈ s
        · simp [mask,patch,hj]
        · have nz : j ∉ supp x := fun h => hj (hx h)
          have hh : x j = 0 := by simpa [supp] using nz
          simp [mask,hj,hh]
      simp [cell,eq]
    · funext j
      by_cases hj : j ∈ s
      · simpa [mask,hj] using (congrFun e j).symm
      · simp [mask,patch,hj]
variable (W : Finset (Finset D)) (extn : Label (X := X) W → Finset D)

theorem attainable (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W)
    (h : ∀ i, extn i ∈ W ∧ supp i.val ⊆ extn i) :
    valid W (fun i => cell (extn i) i.val) := by
  constructor
  · intro i z hz
    by_contra hn
    exact hz (down _ (h i).1 _ (within _ _ _ hn).2)
  rw [Matrix.det_apply, sum_eq_single_of_mem 1 (mem_univ _)]
  · simp only [Matrix.of_apply, Equiv.Perm.one_apply, map_one, one_smul]
    apply prod_ne_zero_iff.mpr
    intro i _
    rw [on_level _ _ _ (h i).2 rfl, if_pos rfl]
    exact pow_ne_zero _ (by norm_num)
  · intro σ _ hn
    suffices he : (∏ i, coeff i.val (cell (extn (σ i)) (σ i).val)) = 0 by
      simp only [Matrix.of_apply, he, smul_zero]
    by_contra ne
    have nz := prod_ne_zero_iff.mp ne
    have sub (i : Label (X := X) W) : supp (σ i).val ⊆ supp i.val :=
      (within _ _ _ (nz i (mem_univ _))).1
    apply hn
    ext i : 1
    have same : supp (σ i).val = supp i.val := by
      apply eq_of_subset_of_card_le (sub i)
      by_contra hlt
      have hsum := sum_lt_sum (s := univ)
        (fun j _ => card_le_card (sub j)) ⟨i,mem_univ _,lt_of_not_ge hlt⟩
      exact (Equiv.sum_comp σ (fun j => (supp j.val).card)).not_lt hsum
    have hit := nz i (mem_univ _)
    rw [on_level _ _ _ (h (σ i)).2 same] at hit
    exact Subtype.ext (by_contra fun he => hit (if_neg (Ne.symm he)))

theorem minimum_writes (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W)
    (h : ∀ i, extn i ∈ W ∧ supp i.val ⊆ extn i)
    (best : ∀ i s, s ∈ W → supp i.val ⊆ s →
      (zeros X (extn i)).card ≤ (zeros X s).card) :
    IsLeast {n | ∃ rows : Label (X := X) W → Point X → ℝ, valid W rows ∧ cost W rows = n}
      (∑ i, (zeros X (extn i)).card) := by
  constructor
  · refine ⟨_, attainable W extn down h, ?_⟩
    exact sum_congr rfl fun i _ => cost_cell _ _ (h i).2
  · rintro _ ⟨rows, hv, rfl⟩
    exact minimum W extn best rows hv

#print axioms minimum_writes
end
end Grid
