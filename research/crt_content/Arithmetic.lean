import Optimal
import Mathlib.Data.Nat.Totient

open Finset
namespace Grid
noncomputable section

variable {D : Type} [Fintype D] [DecidableEq D]
variable {X : D → Type} [∀ i, Zero (X i)] [∀ i, DecidableEq (X i)] [∀ i, Fintype (X i)]

theorem totient_fibres {I : Type} [Fintype I] (M : Finset ℕ)
    (pos : ∀ d ∈ M, 0 < d) (closed : ∀ d ∈ M, ∀ k, k ∣ d → k ∈ M)
    (ord : I → ℕ) (counts : ∀ d ∈ M, (univ.filter fun i => ord i ∣ d).card = d)
    (d : ℕ) (hd : d ∈ M) : (univ.filter fun i => ord i = d).card = d.totient := by
  induction d using Nat.strong_induction_on with
  | h d ih =>
    have hn := (pos d hd).ne'
    let f := fun k => (univ.filter fun i => ord i = k).card
    have eq : ∑ k ∈ d.divisors, f k = ∑ k ∈ d.divisors, k.totient := by
      rw [Nat.sum_totient]
      refine Eq.trans ?_ (counts d hd)
      have maps : ∀ i ∈ univ.filter (fun i => ord i ∣ d), ord i ∈ d.divisors :=
        fun i hi => Nat.mem_divisors.mpr ⟨(mem_filter.mp hi).2,hn⟩
      have a := sum_fiberwise_of_maps_to maps (fun _ => (1:ℕ))
      simp only [sum_const, smul_eq_mul, mul_one] at a
      refine Eq.trans (sum_congr rfl ?_) a
      intro k hk
      unfold f
      congr 1
      ext i
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨fun h => ⟨h.symm ▸ (Nat.mem_divisors.mp hk).1,h⟩, And.right⟩
    have mem := Nat.mem_divisors.mpr ⟨dvd_refl d,hn⟩
    rw [← add_sum_erase _ _ mem, ← add_sum_erase _ Nat.totient mem] at eq
    have rest : ∑ k ∈ d.divisors.erase d, f k = ∑ k ∈ d.divisors.erase d, k.totient := by
      apply sum_congr rfl
      intro k hk
      have hkd := (Nat.mem_divisors.mp (mem_of_mem_erase hk)).1
      exact ih k (lt_of_le_of_ne (Nat.le_of_dvd (pos d hd) hkd) (ne_of_mem_erase hk))
        (closed d hd k hkd)
    rw [rest] at eq
    exact Nat.add_right_cancel eq

variable (W : Finset (Finset D)) (M : Finset ℕ)
variable (digits : ℕ → Finset D) (ord : Label (X := X) W → ℕ)

theorem arithmetic_minimum
    (down : ∀ s ∈ W, ∀ t, t ⊆ s → t ∈ W)
    (pos : ∀ d ∈ M, 0 < d) (closed : ∀ d ∈ M, ∀ k, k ∣ d → k ∈ M)
    (mem : ∀ i, ord i ∈ M)
    (span : ∀ s ∈ W, ∃ m ∈ M, s ⊆ digits m)
    (inside : ∀ m ∈ M, digits m ∈ W)
    (rule : ∀ i m, m ∈ M → (supp i.val ⊆ digits m ↔ ord i ∣ m))
    (size : ∀ m ∈ M, (univ.filter fun i : Label (X := X) W => supp i.val ⊆ digits m).card = m)
    (fibres : ∀ m ∈ M, (zeros X (digits m)).card * m = Fintype.card (Point X))
    (top : ℕ → ℕ) (best : ∀ d ∈ M, top d ∈ M ∧ d ∣ top d ∧ ∀ m ∈ M, d ∣ m → m ≤ top d) :
    IsLeast {n | ∃ rows : Label (X := X) W → Point X → ℝ, valid W rows ∧ cost W rows = n}
      (∑ d ∈ M, d.totient * (Fintype.card (Point X) / top d)) := by
  let e := fun i => digits (top (ord i))
  have he (i) : e i ∈ W ∧ supp i.val ⊆ e i := by
    obtain ⟨a,b,_⟩ := best _ (mem i)
    exact ⟨inside _ a, (rule i _ a).mpr b⟩
  have cheap (i) (s) (hs : s ∈ W) (hi : supp i.val ⊆ s) :
      (zeros X (e i)).card ≤ (zeros X s).card := by
    obtain ⟨m,hm,hsu⟩ := span s hs
    have ht := best _ (mem i)
    have le := ht.2.2 m hm ((rule i m hm).mp (hi.trans hsu))
    apply Nat.le_of_mul_le_mul_right _ (pos _ ht.1)
    rw [show (zeros X (e i)).card * top (ord i) = _ from fibres _ ht.1, ← fibres m hm]
    refine Nat.mul_le_mul (card_le_card ?_) le
    intro y hy
    have hh := (mem_filter.mp hy).2
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    funext j
    by_cases hj : j ∈ s
    · simpa [mask, hsu hj, hj] using congrFun hh j
    · simp [mask, hj]
  have counts (d) (hd : d ∈ M) : (univ.filter fun i => ord i ∣ d).card = d := by
    refine Eq.trans ?_ (size d hd)
    congr 1
    ext i; simp [rule i d hd]
  have total := sum_fiberwise_of_maps_to (s := univ) (t := M) (g := ord)
    (fun i _ => mem i) (fun i => (zeros X (e i)).card)
  have eq : (∑ d ∈ M, d.totient * (Fintype.card (Point X) / top d)) =
      ∑ i, (zeros X (e i)).card := by
    refine Eq.trans (sum_congr rfl ?_) total
    intro d hd
    have ht := (best d hd).1
    rw [← totient_fibres M pos closed ord counts d hd, ← fibres _ ht,
      Nat.mul_div_cancel _ (pos _ ht)]
    rw [← smul_eq_mul, ← sum_const]
    apply sum_congr rfl
    intro i hi
    simp [e, (mem_filter.mp hi).2]
  rw [eq]
  exact minimum_writes W e down he cheap

#print axioms arithmetic_minimum
end
end Grid
