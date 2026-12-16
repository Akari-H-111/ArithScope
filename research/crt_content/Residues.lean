import Arithmetic

open Finset
namespace Grid
noncomputable section
variable {D : Type} [Fintype D] [DecidableEq D]
variable {X : D → Type} [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)] [∀ i, Fintype (X i)]
variable (W : Finset (Finset D))

def short (s : Finset D) := (univ : Finset (Label (X := X) W)).filter fun i => supp i.val ⊆ s

def cut (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W)
    (s : Finset D) (hs : s ∈ W) (x : Point X) : ↥(short (X := X) W s) := by
  have sub : supp (mask s x) ⊆ s := by
    intro j hj
    by_contra he
    simp [supp,mask,he] at hj
  exact ⟨⟨mask s x, down s hs _ sub⟩, mem_filter.mpr ⟨mem_univ _,sub⟩⟩

theorem fix_short (s : Finset D) (a : ↥(short (X := X) W s)) :
    mask s a.val.val = a.val.val := by
  have sub : supp a.val.val ⊆ s := (mem_filter.mp a.property).2
  funext j
  by_cases hj : j ∈ s
  · simp [mask,hj]
  · have nz : j ∉ supp a.val.val := fun h => hj (sub h)
    simpa [mask,hj] using (show a.val.val j = 0 by simpa [supp] using nz).symm

def decompose (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W)
    (s : Finset D) (hs : s ∈ W) :
    Point X ≃ ↥(zeros X s) × ↥(short (X := X) W s) where
  toFun x := (⟨mask sᶜ x, mem_filter.mpr ⟨mem_univ _, by
    funext j; by_cases hj : j ∈ s <;> simp [mask,hj]⟩⟩, cut W down s hs x)
  invFun a := patch s a.2.val.val a.1.val
  left_inv x := by funext j; by_cases hj : j ∈ s <;> simp [mask,patch,cut,hj]
  right_inv a := by
    apply Prod.ext
    · apply Subtype.ext
      have eq : mask s a.1.val = 0 := (mem_filter.mp a.1.property).2
      funext j
      by_cases hj : j ∈ s
      · simpa [mask,hj] using (congrFun eq j).symm
      · simp [mask,patch,hj]
    · apply Subtype.ext
      apply Subtype.ext
      funext j
      by_cases hj : j ∈ s
      · simp [cut,mask,patch,hj]
      · simpa [cut,mask,patch,hj] using congrFun (fix_short W s a.2) j

theorem count_residues (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W)
    (s : Finset D) (hs : s ∈ W) (m : ℕ)
    (code : Point X → Fin m) (onto : Function.Surjective code)
    (same : ∀ x y, code x = code y ↔ mask s x = mask s y) :
    (short (X := X) W s).card = m ∧ (zeros X s).card * m = Fintype.card (Point X) := by
  let f := fun a : ↥(short (X := X) W s) => code a.val.val
  have bij : Function.Bijective f := by
    constructor
    · intro a b h
      exact Subtype.ext (Subtype.ext ((fix_short W s a).symm.trans
        (((same _ _).mp h).trans (fix_short W s b))))
    · intro b
      obtain ⟨x,hx⟩ := onto b
      refine ⟨cut W down s hs x, ?_⟩
      rw [← hx]
      exact (same _ _).mpr (fix_short W s (cut W down s hs x))
  have count := Fintype.card_congr (Equiv.ofBijective f bij)
  rw [Fintype.card_coe, Fintype.card_fin] at count
  refine ⟨count, ?_⟩
  have h := Fintype.card_congr (decompose (X := X) W down s hs)
  rwa [Fintype.card_prod, Fintype.card_coe, Fintype.card_coe, count, eq_comm] at h

#print axioms count_residues
end
end Grid
