import Bands

namespace Unified
noncomputable section
open Grid Grid.CRTCode Digit PrimeStep Finset
open scoped Classical
variable {D : Type} [Fintype D] [DecidableEq D] (p q : D → ℕ) [∀ i, NeZero (p i)]
variable (N : ℕ) [NeZero N] (all : ∀ i, q i * p i ∣ N)
    (sizeD : ∀ d ∈ N.divisors, ∏ i ∈ digits p q d, p i = d)
    (sep : ∀ d ∈ N.divisors, Separates p q d)

include all sizeD in
theorem chart_size : Fintype.card (Site (Z p)) = N := by
  have h := sizeD N (Nat.mem_divisors.mpr ⟨dvd_refl _, NeZero.ne _⟩)
  have he : digits p q N = univ := by ext i; simp [digits,all]
  rw [he] at h
  rw [Fintype.card_pi]
  simpa only [ZMod.card] using h

def chart : ZMod N ≃ Site (Z p) := by
  refine Equiv.ofBijective (fun a : ZMod N => expand p q a.val) ?_
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  refine ⟨?_, (ZMod.card N).trans (chart_size p q N all sizeD).symm⟩
  intro a b eq
  apply ZMod.val_injective
  apply sep N (Nat.mem_divisors.mpr ⟨dvd_refl _,NeZero.ne _⟩) a.val a.val_lt b.val b.val_lt
  intro j _
  simpa only [expand,ZMod.val_natCast] using congrArg ZMod.val (congrFun eq j)

variable (m n : ℕ) [Fintype (Sites m n)] (hp : N.Coprime (m+2)) (levels : ℕ → ℕ → Bool)

def cyclic (s : ℕ) (x : ZMod (N * (m+2)^n) → ℤ) :=
  observed m n (order p q) levels ((m+2)^s) (fun a =>
    Profile.reduce _ (histogram m n (chart p q N all sizeD sep) (hp.pow_right n) x a))

theorem arithmetic_smith (s : ℕ) :
    ∃ v : ℕ → Sites m n → ℕ,
      (∀ d i, (weights m (levels d) n i = 0 ∧ v d i = s) ∨
        weights m (levels d) n i = radix m ^ v d i) ∧
      Nat.card (Set.range (cyclic p q N all sizeD sep m n hp levels s)) =
        (m+2) ^ ∑ d ∈ N.divisors, d.totient * Mixed.logSize (v d) s := by
  let t := (m+2)^s
  let f := fun x : ZMod (N * (m+2)^n) → ℤ =>
    fun a => Profile.reduce t (histogram m n (chart p q N all sizeD sep) (hp.pow_right n) x a)
  have onto : Function.Surjective f := by
    intro v
    obtain ⟨x,hx⟩ := onto_histogram m n (chart p q N all sizeD sep) (hp.pow_right n)
      (fun a i => (v a i).cast)
    exact ⟨x, by unfold f; rw [hx]; exact funext fun a => funext fun i => ZMod.intCast_zmod_cast _⟩
  have hc : (Fintype.card (Site (Z p))).Coprime t := by
    rw [chart_size p q N all sizeD]; exact hp.pow_right _
  have div (a : Site (Z p)) : order p q a ∣ N :=
    Finset.lcm_dvd_iff.mpr (fun j _ => all j)
  have count (d) (hd : d ∈ N.divisors) := labels p q d (sizeD d hd)
  let : ∀ d, Fintype (Set.range (Profile.reduce t ∘ transform m (levels d) n)) :=
    fun _ => Fintype.ofFinite _
  choose v hv card using fun d => Profile.tower_count m (levels d) n s
  refine ⟨v,hv,?_⟩
  change Nat.card (Set.range (observed m n (order p q) levels t ∘ f)) = _
  rw [onto.range_comp, grouped m n _ _ t N (NeZero.ne _) hc div count, ← prod_pow_eq_pow_sum]
  apply prod_congr rfl
  intro d _
  rw [Nat.card_eq_fintype_card, card, mul_comm (Nat.totient d), pow_mul]

#print axioms ramanujan
#print axioms arithmetic_smith
end
end Unified
