import Assemble

open PrimeStep Finset Digit
namespace Unified
noncomputable section
open scoped Classical

variable {I C : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]

def matchesBand (k : I → Mode) (a : Site Y) : Prop :=
  ∀ i, match k i with
  | .off => a i = 0
  | .top => a i ≠ 0
  | .full => True

omit [DecidableEq I] [∀ i, Fintype (Y i)] in
theorem gate {R : Type} [CommRing R] (k : I → Mode) (a : Site Y) :
    (∏ i, (takeDigit (k i) (a i) : R)) = if matchesBand k a then 1 else 0 := by
  split
  · rename_i h
    apply prod_eq_one
    intro i _
    have hi := h i
    cases he : k i <;> simp [he] at hi <;> simp [takeDigit, hi]
  · rename_i h
    unfold matchesBand at h
    obtain ⟨i,hi⟩ := not_forall.mp h
    apply prod_eq_zero (mem_univ i)
    cases he : k i <;> simp [he] at hi <;> simp [takeDigit, hi]

variable (m n : ℕ) [Fintype (Sites m n)]
variable (k : C → I → Mode) (on : C → ℕ → Bool)

def chosen (a : Site Y) (j : ℕ) : Bool :=
  decide (∃ c, matchesBand (k c) a ∧ on c j = true)

def rowsAt (on : C → ℕ → Bool) (q : ℕ) (c : C × Sites m n) (b : Sites m n) : ZMod q :=
  entries (transform m (on c.1) n) c.2 b

omit [DecidableEq I] [∀ i, Fintype (Y i)] in
theorem row_action (q : ℕ) (a : Site Y) (x : Sites m n → ZMod q) (c : C) (i : Sites m n) :
    component (fun z : C × Sites m n => k z.1) (rowsAt m n on q) a x (c,i) =
      if matchesBand (k c) a ∧ on c (stage m n i) then
        matrix (transform m (fun _ => true) n) q x i else 0 := by
  unfold component rowsAt
  rw [gate]
  by_cases h : matchesBand (k c) a
  · have eq (b : Sites m n) : entries (transform m (on c) n) i b =
        if on c (stage m n i) then entries (transform m (fun _ => true) n) i b else 0 :=
      select m n _ _ _
    cases he : on c (stage m n i) <;> simp [matrix, eq, h, he]
  · simp [h]

omit [Fintype I] [DecidableEq I] [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] in
theorem action (q : ℕ) (a : Site Y) (x : Sites m n → ZMod q) (i : Sites m n) :
    matrix (transform m (chosen k on a) n) q x i =
      if ∃ c, matchesBand (k c) a ∧ on c (stage m n i) then
        matrix (transform m (fun _ => true) n) q x i else 0 := by
  have eq (b : Sites m n) : entries (transform m (chosen k on a) n) i b =
      if chosen k on a (stage m n i) then entries (transform m (fun _ => true) n) i b else 0 :=
    select m n _ _ _
  by_cases h : ∃ c, matchesBand (k c) a ∧ on c (stage m n i)
  · simp [matrix, eq, if_pos (show chosen k on a (stage m n i) = true from decide_eq_true h), h]
  · have hh : chosen k on a (stage m n i) ≠ true := by simpa [chosen] using h
    simp [matrix, eq, hh, h]

omit [DecidableEq I] [∀ i, Fintype (Y i)] in
theorem same_observations (q : ℕ) (a : Site Y) (x y : Sites m n → ZMod q) :
    component (fun z : C × Sites m n => k z.1) (rowsAt m n on q) a x =
    component (fun z : C × Sites m n => k z.1) (rowsAt m n on q) a y ↔
    matrix (transform m (chosen k on a) n) q x = matrix (transform m (chosen k on a) n) q y := by
  constructor
  · intro h
    funext i
    rw [action, action]
    split
    · rename_i ht
      obtain ⟨c,hc⟩ := ht
      have eq := congrFun h (c,i)
      rwa [row_action, row_action, if_pos hc, if_pos hc] at eq
    · rfl
  · intro h
    funext ⟨c,i⟩
    rw [row_action,row_action]
    split
    · rename_i ht
      have eq := congrFun h i
      have hh : ∃ b, matchesBand (k b) a ∧ on b (stage m n i) := ⟨c,ht⟩
      rwa [action,action,if_pos hh,if_pos hh] at eq
    · rfl


def bank (q : ℕ) :=
  stack (Y := Y) (fun z : C × Sites m n => k z.1) (rowsAt m n on q)

theorem image_decomposition (q : ℕ) [NeZero q] (cop : (Fintype.card (Site Y)).Coprime q) :
    Nat.card (Set.range (bank (Y := Y) m n k on q)) =
    ∏ a : Site Y, Nat.card (Set.range (Profile.reduce q ∘ transform m (chosen k on a) n)) := by
  classical
  let modes := fun z : C × Sites m n => k z.1
  let g := rowsAt m n on q
  let : Fintype (Set.range (stack (Y := Y) modes g)) := Fintype.ofFinite _
  let : ∀ a : Site Y, Fintype (Set.range (component modes g a)) := fun _ => Fintype.ofFinite _
  unfold bank
  rw [Nat.card_eq_fintype_card, modular_stack q modes g cop]
  apply prod_congr rfl
  intro a _
  have eq := same_range_size _ _ (same_observations m n k on q a)
  rw [matrix_image _ _ (tower_diagonal _ _ _)] at eq
  exact Nat.card_eq_fintype_card.symm.trans eq

theorem smith_unified (s : ℕ) [NeZero ((m+2)^s)]
    (cop : (Fintype.card (Site Y)).Coprime ((m+2)^s)) :
    ∃ v : Site Y → Sites m n → ℕ,
    (∀ a i, (weights m (chosen k on a) n i = 0 ∧ v a i = s) ∨
      weights m (chosen k on a) n i = radix m ^ v a i) ∧
    Nat.card (Set.range (bank (Y := Y) m n k on ((m+2)^s))) =
      (m+2) ^ ∑ a, Mixed.logSize (v a) s := by
  classical
  let q := (m+2)^s
  let : ∀ a : Site Y, Fintype (Set.range (Profile.reduce q ∘ transform m (chosen k on a) n)) :=
    fun _ => Fintype.ofFinite _
  choose v h count using fun a : Site Y => Profile.tower_count m (chosen k on a) n s
  refine ⟨v, h, ?_⟩
  rw [image_decomposition _ _ _ _ _ cop, ← prod_pow_eq_pow_sum]
  apply prod_congr rfl
  intro a _
  exact Nat.card_eq_fintype_card.trans (count a)

#print axioms image_decomposition
#print axioms smith_unified
end
end Unified
