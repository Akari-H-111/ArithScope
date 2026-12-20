import Coverage
import Index

open PrimeStep Digit Finset
namespace Unified
noncomputable section
variable {I C : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]

variable (m n : ℕ) [Fintype (Sites m n)] {N : ℕ}
variable (grid : ZMod N ≃ Site Y) (cop : N.Coprime ((m+2)^n))
variable (k : C → I → Mode) (on : C → ℕ → Bool)

def reorder : ZMod (N * (m+2)^n) ≃ Site Y × Sites m n :=
  (ZMod.chineseRemainder cop).toEquiv.trans
    (grid.prodCongr ((ZMod.finEquiv ((m+2)^n)).symm.toEquiv.trans (coord m n).symm))

def histogram (x : ZMod (N * (m+2)^n) → ℤ) (a : Site Y) (i : Sites m n) :=
  x ((reorder m n grid cop).symm (a,i))

omit [Fintype I] [DecidableEq I] [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)] [Fintype (Sites m n)] in
theorem onto_histogram : Function.Surjective (histogram m n grid cop) := by
  intro z
  refine ⟨fun j => z (reorder m n grid cop j).1 (reorder m n grid cop j).2, ?_⟩
  funext a i
  simp [histogram]

def cyclicReport (q : ℕ) := report m n k on q ∘ histogram m n grid cop

/-- Image size at every precision and exact equality of observations, including
the redundant child, for a cyclic histogram with a CRT digit coding. -/
theorem cyclic_smith [NeZero N] (hp : N.Coprime (m+2)) (s : ℕ) :
    ∃ v : Site Y → Sites m n → ℕ,
    (∀ a i, (weights m (chosen k on a) n i = 0 ∧ v a i = s) ∨
      weights m (chosen k on a) n i = radix m ^ v a i) ∧
    Nat.card (Set.range (cyclicReport m n grid cop k on ((m+2)^s))) =
      (m+2) ^ ∑ a, Mixed.logSize (v a) s ∧
    ∀ x y, cyclicReport m n grid cop k on ((m+2)^s) x =
           cyclicReport m n grid cop k on ((m+2)^s) y ↔
      ∀ a c, Cyclic.full m (on c) ((m+2)^s) n
        (filtered m n (k c) (histogram m n grid cop x) a)
        (filtered m n (k c) (histogram m n grid cop y) a) := by
  have card : Fintype.card (Site Y) = N := (Fintype.card_congr grid).symm.trans (ZMod.card _)
  have hs : (Fintype.card (Site Y)).Coprime ((m+2)^s) := by
    rw [card]; exact hp.pow_right _
  obtain ⟨v,hv,eq,h⟩ := full_smith m n k on s hs
  refine ⟨v,hv,?_,fun x y => h _ _⟩
  unfold cyclicReport
  rw [(onto_histogram m n grid cop).range_comp]
  exact eq

open Grid.CRTCode
def natGrid {J : Type} [Fintype J] [DecidableEq J] (P Q : J → ℕ) [∀ i, NeZero (P i)]
    (M : ℕ) [NeZero M] (sep : Separates P Q M) (count : ∏ i ∈ digits P Q M, P i = M) :
    ZMod M ≃ Site (fun j : ↥(digits P Q M) => ZMod (P j)) :=
  (ZMod.finEquiv M).symm.toEquiv.trans (Equiv.ofBijective _ (toDigits_bijective P Q M sep count))

#print axioms cyclic_smith
end
end Unified
