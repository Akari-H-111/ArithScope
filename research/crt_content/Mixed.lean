import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

namespace Mixed
open Finset
noncomputable section
variable {I X Y : Type} {A B : I → Type}

def block (f : ∀ i, A i → B i) (x : ∀ i, A i) : ∀ i, B i := fun i => f i (x i)

theorem equivalence (f : ∀ i, A i → B i)
    (T : X → Y) (Q : X → ∀ i, A i) (P : (∀ i, B i) → Y)
    (factor : ∀ x, T x = P (block f (Q x)))
    (R : (∀ i, A i) → X) (L : Y → ∀ i, B i)
    (free : Function.Surjective (Q ∘ R))
    (faithful : Function.Injective (L ∘ P)) :
    Nonempty ((∀ i, Set.range (f i)) ≃ Set.range T) := by
  classical
  have onto : Function.Surjective Q := fun x => by
    obtain ⟨a,h⟩ := free x
    exact ⟨R a,h⟩
  let map : (∀ i, Set.range (f i)) → Set.range T := fun y =>
    ⟨P (fun i => (y i).val), by
      choose x hx using fun i => (y i).property
      obtain ⟨z,hz⟩ := onto x
      exact ⟨z, by rw [factor,hz,show block f x = _ from funext hx]⟩⟩
  refine ⟨Equiv.ofBijective map ⟨?_,?_⟩⟩
  · intro a b h
    have eq : (fun i => (a i).val) = (fun i => (b i).val) :=
      faithful (congrArg L (congrArg Subtype.val h))
    exact funext fun i => Subtype.ext (congrFun eq i)
  · rintro ⟨_,x,rfl⟩
    exact ⟨fun i => ⟨_, Q x i, rfl⟩, Subtype.ext (factor x).symm⟩

theorem image_product [Fintype I] (f : ∀ i, A i → B i)
    (T : X → Y) (Q : X → ∀ i, A i) (P : (∀ i, B i) → Y)
    (factor : ∀ x, T x = P (block f (Q x)))
    (R : (∀ i, A i) → X) (L : Y → ∀ i, B i)
    (free : Function.Surjective (Q ∘ R))
    (faithful : Function.Injective (L ∘ P))
    [Fintype (Set.range T)] [∀ i, Fintype (Set.range (f i))] :
    Fintype.card (Set.range T) = ∏ i, Fintype.card (Set.range (f i)) := by
  classical
  obtain ⟨e⟩ := equivalence f T Q P factor R L free faithful
  rw [← Fintype.card_congr e, Fintype.card_pi]

def logSize {J : Type} [Fintype J] (v : J → ℕ) (s : ℕ) := ∑ i, (s - v i)

theorem delta {J : Type} [Fintype J] (v : J → ℕ) (s : ℕ) :
    logSize v (s+1) = logSize v s + (univ.filter fun i => v i ≤ s).card := by
  unfold logSize
  rw [card_filter, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  split <;> omega

theorem recover {J K : Type} [Fintype J] [Fintype K] (v : J → ℕ) (w : K → ℕ)
    (h : ∀ s, logSize v s = logSize w s) (s : ℕ) :
    (univ.filter fun i => v i = s).card = (univ.filter fun i => w i = s).card := by
  have cut (n : ℕ) : (univ.filter fun i => v i ≤ n).card = (univ.filter fun i => w i ≤ n).card := by
    have e := h (n+1)
    rw [delta,delta,h n] at e
    exact Nat.add_left_cancel e
  cases s with
  | zero => simpa using cut 0
  | succ s =>
    have step {U : Type} [Fintype U] (a : U → ℕ) :
        (univ.filter fun i => a i ≤ s+1).card = (univ.filter fun i => a i ≤ s).card +
          (univ.filter fun i => a i = s+1).card := by
      simp only [card_filter, ← sum_add_distrib]
      apply sum_congr rfl
      intro i _
      split_ifs <;> omega
    have e := cut (s+1)
    rw [step,step,cut s] at e
    exact Nat.add_left_cancel e

#print axioms image_product
#print axioms recover
end
end Mixed
