import Grid
open Finset
namespace Grid
noncomputable section
variable {D : Type} [Fintype D] [DecidableEq D]
variable {X : D → Type} [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)] [∀ i, Fintype (X i)]

def zeros (X : D → Type) [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)]
    [∀ i, Fintype (X i)] (s : Finset D) := univ.filter fun y : Point X => mask s y = 0

def active (f : Point X → ℝ) := univ.filter fun y => f y ≠ 0

theorem support_bound (f : Point X → ℝ) (x : Point X) (hx : coeff x f ≠ 0)
    (h : ∀ z, supp x ⊂ supp z → coeff z f = 0) :
    (zeros X (supp x)).card ≤ (active f).card := by
  apply card_le_card_of_surjOn (mask (supp x)ᶜ)
  intro y hy
  have hy' : mask (supp x) y = 0 := (mem_filter.mp hy).2
  have ne : box (supp x) x y f ≠ 0 := (persistent f x h y).trans_ne hx
  obtain ⟨t, _, ht⟩ := exists_ne_zero_of_sum_ne_zero ne
  refine ⟨patch (supp x) (mask t x) y, mem_filter.mpr ⟨mem_univ _, ?_⟩, ?_⟩
  · exact right_ne_zero_of_mul ht
  funext j
  by_cases hj : j ∈ supp x
  · simpa [mask, hj] using (congrFun hy' j).symm
  · simp [mask, patch, hj]

variable (W : Finset (Finset D))
abbrev Label := {x : Point X // supp x ∈ W}

def valid (rows : Label (X := X) W → Point X → ℝ) : Prop :=
  (∀ i z, supp z ∉ W → coeff z (rows i) = 0) ∧
  (Matrix.of fun i j => coeff j.val (rows i) : Matrix (Label (X := X) W) (Label W) ℝ).det ≠ 0

def cost (rows : Label (X := X) W → Point X → ℝ) := ∑ i, (active (rows i)).card

variable (extn : Label (X := X) W → Finset D)

theorem minimum (opt : ∀ i s, s ∈ W → supp i.val ⊆ s →
    (zeros X (extn i)).card ≤ (zeros X s).card)
    (rows : Label (X := X) W → Point X → ℝ) (hv : valid W rows) :
    (∑ i, (zeros X (extn i)).card) ≤ cost W rows := by
  have h := hv.2
  rw [Matrix.det_apply] at h
  obtain ⟨σ, _, hn⟩ := exists_ne_zero_of_sum_ne_zero h
  have hp : ∀ i, coeff i.val (rows (σ i)) ≠ 0 := by
    simp only [Matrix.of_apply] at hn
    have prod : ∏ i : Label (X := X) W, coeff i.val (rows (σ i)) ≠ 0 := by
      intro e; exact hn (by rw [e, smul_zero])
    exact fun i => prod_ne_zero_iff.mp prod i (mem_univ i)
  unfold cost
  rw [← Equiv.sum_comp σ (fun i => (active (rows i)).card)]
  apply sum_le_sum
  intro i _
  let S := univ.filter fun z => supp i.val ⊆ supp z ∧ coeff z (rows (σ i)) ≠ 0
  obtain ⟨z,hz,hm⟩ := S.exists_max_image (fun z => (supp z).card)
    ⟨i.val, mem_filter.mpr ⟨mem_univ _, Subset.rfl, hp i⟩⟩
  obtain ⟨hs,hnz⟩ := (mem_filter.mp hz).2
  have hw : supp z ∈ W := by
    by_contra hh
    exact hnz (hv.1 _ _ hh)
  refine (opt i _ hw hs).trans (support_bound _ _ hnz ?_)
  intro u hu
  by_contra he
  exact (not_lt_of_ge (hm u (mem_filter.mpr ⟨mem_univ _, hs.trans hu.1, he⟩))) (card_lt_card hu)

end
end Grid
